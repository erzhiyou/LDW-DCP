# -*- coding: utf-8 -*-
"""Compute unified E6 paired statistical tests (mean+-SD, paired Wilcoxon p,
bootstrap 95% CI, per-image win rate) for LDW-DCP (simplified default) vs
all physics & deep baselines across all datasets.
"""
import os
import sys
import csv
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABD = os.path.join(ROOT, "results", "tables")


def bootstrap_ci(diff, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def load_per_image_map():
    """Returns data[dataset][method][image] = dict(psnr, ssim, de2000)."""
    data = {}

    def add(ds, method, img, p, s, de):
        data.setdefault(ds, {}).setdefault(method, {})[img] = dict(psnr=float(p), ssim=float(s), de2000=float(de))

    # 1. LDW-DCP per-image
    for r in csv.DictReader(open(os.path.join(TABD, "ldw_dcp_per_image.csv"), encoding="utf-8")):
        add(r["dataset"], r["variant"], r["image"], r["psnr"], r["ssim"], r["de2000"])

    # 2. P0 E1-E4 per-image (sRGB_DCP+FGF, Lin_DCP+FGF, ARP_Full, etc.)
    for r in csv.DictReader(open(os.path.join(TABD, "p0_e1_e4_per_image.csv"), encoding="utf-8")):
        add(r["dataset"], r["variant"], r["image"], r["psnr"], r["ssim"], r["de2000"])

    # 3. Original public & synth CSVs (CAP, AOD-Net, sRGB DCP)
    orig_files = [
        ("SOTS_outdoor", "public_SOTS_outdoor.csv"),
        ("OHAZE", "public_OHAZE.csv"),
        ("IHAZE", "public_IHAZE.csv"),
        ("NHHAZE", "public_NHHAZE.csv"),
        ("DenseHaze", "public_DenseHaze.csv"),
        ("Synth_Homog", "benchmark_test.csv"),
        ("Synth_NonHomog", "benchmark_test_nonuniform.csv"),
    ]
    for ds, fn in orig_files:
        p = os.path.join(TABD, fn)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["method"] in ("DCP", "CAP", "AOD-Net"):
                add(ds, r["method"], r["image"], r["psnr"], r["ssim"], r["de2000"])

    # 4. E5 faithful physics baselines (BCCR_Meng13, HazeLines_Berman, DCP_SkyTol_Xu12, DCP_MinFus_25)
    e5p = os.path.join(TABD, "e5_physics_baselines_per_image.csv")
    if os.path.exists(e5p):
        for r in csv.DictReader(open(e5p, encoding="utf-8")):
            add(r["dataset"], r["method"], r["image"], r["psnr"], r["ssim"], r["de2000"])

    return data


def main():
    data = load_per_image_map()
    ours_key = "LDW-DCP_g22"
    baselines_order = [
        "DCP", "Lin_DCP+FGF", "CAP", "BCCR_Meng13", "HazeLines_Berman",
        "DCP_SkyTol_Xu12", "DCP_MinFus_25", "AOD-Net", "ARP_Full"
    ]
    out_rows = []
    for ds in ("SOTS_outdoor", "OHAZE", "IHAZE", "NHHAZE", "DenseHaze", "Synth_Homog", "Synth_NonHomog"):
        if ds not in data or ours_key not in data[ds]:
            continue
        omap = data[ds][ours_key]
        imgs = sorted(omap.keys())
        print(f"\n================ E6 (LDW-DCP_g22) on {ds} (N={len(imgs)}) ================")
        for m in baselines_order:
            if m not in data[ds]:
                continue
            bmap = data[ds][m]
            common = [im for im in imgs if im in bmap]
            if len(common) < 5:
                continue
            for met in ("psnr", "ssim", "de2000"):
                ov = np.array([omap[im][met] for im in common])
                bv = np.array([bmap[im][met] for im in common])
                diff = ov - bv
                lo, hi = bootstrap_ci(diff)
                try:
                    _, pval = wilcoxon(diff)
                except ValueError:
                    pval = 1.0
                win = float(np.mean(ov < bv)) if met == "de2000" else float(np.mean(ov > bv))
                out_rows.append(dict(
                    dataset=ds, n=len(common), ours=ours_key, baseline=m, metric=met,
                    ours_mean=float(ov.mean()), ours_sd=float(ov.std(ddof=1)),
                    base_mean=float(bv.mean()), base_sd=float(bv.std(ddof=1)),
                    diff_mean=float(diff.mean()), ci_lo=lo, ci_hi=hi,
                    wilcoxon_p=float(pval), win_rate=win,
                ))
                if met == "psnr":
                    print(f"  vs {m:<17s} | PSNR {ov.mean():.2f}±{ov.std(ddof=1):.2f} vs {bv.mean():.2f}±{bv.std(ddof=1):.2f} "
                          f"| diff={diff.mean():+.3f} [{lo:+.3f},{hi:+.3f}] | p={pval:.2e} | win={win*100:.1f}%")

    out_path = os.path.join(TABD, "e6_ldw_stats.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("\nSaved", out_path)


if __name__ == "__main__":
    main()
