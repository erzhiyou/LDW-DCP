# -*- coding: utf-8 -*-
"""P0 Step 1:
- E6: Statistical significance tests (mean+-SD, paired Wilcoxon, bootstrap 95% CI, win rate)
      from existing per-image CSVs across all 6 datasets (synthetic + 5 public).
- E5 (part 1): DCP reference audit across standard literature implementations on
      SOTS-outdoor (500), O-HAZE (45), and I-HAZE (30).
"""
import os
import sys
import csv
import json
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import imread, psnr, ssim, ciede2000, dark_channel, guided_filter, fast_guided_filter, luminance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABD = os.path.join(ROOT, "results", "tables")
PUB = os.path.join(ROOT, "data", "public")


def bootstrap_ci(diff, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def run_e6():
    print("\n================ E6: STATISTICAL SIGNIFICANCE ================")
    datasets = [
        ("SOTS_outdoor", os.path.join(TABD, "public_SOTS_outdoor.csv")),
        ("OHAZE", os.path.join(TABD, "public_OHAZE.csv")),
        ("IHAZE", os.path.join(TABD, "public_IHAZE.csv")),
        ("NHHAZE", os.path.join(TABD, "public_NHHAZE.csv")),
        ("DenseHaze", os.path.join(TABD, "public_DenseHaze.csv")),
        ("Synth_Homog", os.path.join(TABD, "benchmark_test.csv")),
        ("Synth_NonHomog", os.path.join(TABD, "benchmark_test_nonuniform.csv")),
    ]
    out_rows = []
    for ds_name, path in datasets:
        if not os.path.exists(path):
            continue
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        by_m = {}
        for r in rows:
            by_m.setdefault(r["method"], {})[r["image"]] = r
        ours_key = "ARP-DCP(本文)" if "ARP-DCP(本文)" in by_m else "ARP-DCP"
        if ours_key not in by_m:
            continue
        ours_map = by_m[ours_key]
        imgs = sorted(ours_map.keys())
        print(f"\n--- {ds_name} (N={len(imgs)}) ---")
        for m in by_m:
            if m == ours_key:
                for met in ("psnr", "ssim", "de2000"):
                    vals = np.array([float(ours_map[im][met]) for im in imgs])
                    out_rows.append(dict(
                        dataset=ds_name, n=len(imgs), baseline="ARP-DCP(self)", metric=met,
                        ours_mean=float(vals.mean()), ours_sd=float(vals.std(ddof=1)),
                        base_mean=float(vals.mean()), base_sd=float(vals.std(ddof=1)),
                        diff_mean=0.0, ci_lo=0.0, ci_hi=0.0, wilcoxon_p=1.0, win_rate=0.0
                    ))
                continue
            bmap = by_m[m]
            common_imgs = [im for im in imgs if im in bmap]
            for met in ("psnr", "ssim", "de2000"):
                ov = np.array([float(ours_map[im][met]) for im in common_imgs])
                bv = np.array([float(bmap[im][met]) for im in common_imgs])
                diff = ov - bv  # for de2000, negative diff means Ours is better
                lo, hi = bootstrap_ci(diff)
                try:
                    stat, pval = wilcoxon(diff)
                except ValueError:
                    pval = 1.0
                if met == "de2000":
                    win = float(np.mean(ov < bv))
                else:
                    win = float(np.mean(ov > bv))
                out_rows.append(dict(
                    dataset=ds_name, n=len(common_imgs), baseline=m, metric=met,
                    ours_mean=float(ov.mean()), ours_sd=float(ov.std(ddof=1)),
                    base_mean=float(bv.mean()), base_sd=float(bv.std(ddof=1)),
                    diff_mean=float(diff.mean()), ci_lo=lo, ci_hi=hi,
                    wilcoxon_p=float(pval), win_rate=win
                ))
                if met == "psnr":
                    print(f"  vs {m:<12s} | PSNR: {ov.mean():.2f}±{ov.std(ddof=1):.2f} vs "
                          f"{bv.mean():.2f}±{bv.std(ddof=1):.2f} | diff={diff.mean():+.3f} "
                          f"[{lo:+.3f}, {hi:+.3f}] | p={pval:.2e} | win={win*100:.1f}%")
    out_path = os.path.join(TABD, "e6_stats.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("Saved", out_path)


def estimate_A_he_max(img, r=7, top=0.001, cap=None):
    """He et al. 2011 original: pixel with highest intensity among top 0.1% dark channel pixels."""
    dark = dark_channel(img, r)
    flat = dark.ravel()
    n = max(int(top * flat.size), 1)
    idx = np.argpartition(flat, -n)[-n:]
    px = img.reshape(-1, 3)[idx]
    inten = px.sum(axis=1)
    A = px[np.argmax(inten)]
    if cap is not None:
        A = np.minimum(A, cap)
    return A


def estimate_A_mean(img, r=7, top=0.001, cap=None):
    dark = dark_channel(img, r)
    flat = dark.ravel()
    n = max(int(top * flat.size), 1)
    idx = np.argpartition(flat, -n)[-n:]
    A = img.reshape(-1, 3)[idx].mean(axis=0)
    if cap is not None:
        A = np.minimum(A, cap)
    return A


def dcp_variant(img, A_mode="mean", r=7, omega=0.95, gf_r=16, eps=1e-3, t0=0.1,
                cap=None, fast_gf=False, guide_mode="gray"):
    if A_mode == "mean":
        A = estimate_A_mean(img, r=r, cap=cap)
    elif A_mode == "he_max":
        A = estimate_A_he_max(img, r=r, cap=cap)
    else:
        raise ValueError(A_mode)
    A = np.maximum(A, 1e-3)
    t = 1.0 - omega * dark_channel(img / A[None, None, :], r)
    g = luminance(img) if guide_mode == "gray" else img.mean(axis=2)
    if fast_gf:
        t_ref = fast_guided_filter(g, t, gf_r, eps)
    else:
        t_ref = guided_filter(g, t, gf_r, eps)
    t_ref = np.maximum(t_ref, t0)[..., None]
    out = np.clip((img - A[None, None, :]) / t_ref + A[None, None, :], 0, 1)
    return out


def run_e5_dcp_audit():
    print("\n================ E5: DCP REFERENCE AUDIT ================")
    variants = [
        ("DCP_ours(meanA,r7,gf16,e-3)",      dict(A_mode="mean",   r=7, omega=0.95, gf_r=16, eps=1e-3, t0=0.1)),
        ("DCP_HeMax(maxA,r7,gf16,e-3)",      dict(A_mode="he_max", r=7, omega=0.95, gf_r=16, eps=1e-3, t0=0.1)),
        ("DCP_He2013(maxA,r7,gf60,e-4)",     dict(A_mode="he_max", r=7, omega=0.95, gf_r=60, eps=1e-4, t0=0.1)),
        ("DCP_He2013_e3(maxA,r7,gf60,e-3)",  dict(A_mode="he_max", r=7, omega=0.95, gf_r=60, eps=1e-3, t0=0.1)),
        ("DCP_Mean_gf60(meanA,r7,gf60,e-4)", dict(A_mode="mean",   r=7, omega=0.95, gf_r=60, eps=1e-4, t0=0.1)),
        ("DCP_IPOL_cap(maxA,cap220,gf60)",   dict(A_mode="he_max", r=7, omega=0.95, gf_r=60, eps=1e-4, t0=0.1, cap=220/255.0)),
        ("DCP_FastGF(meanA,r7,fgf16,e-3)",   dict(A_mode="mean",   r=7, omega=0.95, gf_r=16, eps=1e-3, t0=0.1, fast_gf=True)),
        ("DCP_w85(he_max,w0.85,gf60,e-4)",   dict(A_mode="he_max", r=7, omega=0.85, gf_r=60, eps=1e-4, t0=0.1)),
    ]
    rows = []
    for tag in ("SOTS_outdoor", "OHAZE", "IHAZE"):
        d = os.path.join(PUB, tag)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        ims = [(m["name"], imread(os.path.join(d, "hazy", m["name"] + ".png")),
                imread(os.path.join(d, "clean", m["name"] + ".png"))) for m in meta]
        print(f"\n--- {tag} (N={len(ims)}) ---")
        for vname, kw in variants:
            ps, ss = [], []
            for _, hz, cl in ims:
                out = dcp_variant(hz, **kw)
                ps.append(psnr(out, cl))
                ss.append(ssim(out, cl))
            rows.append(dict(dataset=tag, variant=vname, n=len(ims),
                             psnr=float(np.mean(ps)), ssim=float(np.mean(ss))))
            print(f"  {vname:<34s} | PSNR={np.mean(ps):.3f} dB | SSIM={np.mean(ss):.4f}")
    out_path = os.path.join(TABD, "e5_dcp_audit.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved", out_path)


if __name__ == "__main__":
    run_e6()
    run_e5_dcp_audit()
