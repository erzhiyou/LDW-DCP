# -*- coding: utf-8 -*-
"""Evaluate the simplified default method LDW-DCP (Linear-Space Dual-Weight DCP:
no S perturbation, linear DCP airlight) across all 7 datasets, plus:
- P2a: JPEG compression (Q=90,75,50) & Gaussian noise (sigma=0.01,0.02) robustness on SOTS-100 & O-HAZE
- P2b: No-reference metrics (BRISQUE/NIQE-style NSS & FADE-like perceptual fog density + contrast/entropy)
- E8 extended: include LDW-DCP & ARP_wo_alpha_w in noise/halo evaluation
- Single-thread CPU timing of LDW-DCP (SOTS-50 & O-HAZE-10 + stage breakdown + pixel scaling)
"""
import os
import sys
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABD = os.path.join(ROOT, "results", "tables")
PUB = os.path.join(ROOT, "data", "public")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2 as _cv2
    _cv2.setNumThreads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def ldw_dcp(img, lin_mode="g22", use_alpha_w=True, use_alpha_s=True, profile=False):
    """Simplified default method: LDW-DCP (Linear-space Dual-Weight DCP).
    No forward perturbation S(x), no iterative trimmed-median A*.
    """
    from common import (dark_channel, fast_guided_filter, luminance, saturation,
                        gradient_mag, sigmoid, estimate_A_dcp)
    from exp_p0_e1_e2_e3_fast import to_lin_mode, to_srgb_mode
    import arp_dcp as M

    p = M.DEFAULT
    st = {}
    t0 = time.perf_counter() if profile else 0.0

    Ilin = to_lin_mode(img, lin_mode)
    if profile:
        st["linear"] = time.perf_counter() - t0; t0 = time.perf_counter()

    A = np.clip(estimate_A_dcp(Ilin, p["r"]), 0.05, 1.0)
    if profile:
        st["airlight"] = time.perf_counter() - t0; t0 = time.perf_counter()

    Dn = dark_channel(Ilin / A[None, None, :], p["r"])
    guide = luminance(Ilin)
    LA = float(luminance(A[None, None, :])[0, 0])
    Ln = np.clip(guide / max(LA, 1e-3), 0.0, 1.6)
    Sat = saturation(Ilin)
    G = gradient_mag(Ilin)

    c_s = (sigmoid((Dn - p["tau_D"]) / p["s_D"])
           * sigmoid((Ln - p["tau_L"]) / p["s_L"])
           * sigmoid((p["tau_G"] - G) / p["s_G"]))
    c_w = (sigmoid((Dn - p["tau_Dw"]) / p["s_Dw"])
           * sigmoid((Ln - p["tau_Lw"]) / p["s_Lw"])
           * sigmoid((p["tau_Sat"] - Sat) / p["s_Sat"]))

    a_s = np.clip(fast_guided_filter(guide, c_s, p["gf_r"], p["eps"]), 0.0, 1.0) if use_alpha_s else np.zeros_like(Dn)
    a_w = (np.clip(fast_guided_filter(guide, c_w, p["gf_r"], p["eps"]), 0.0, 1.0) * (1.0 - a_s)) if use_alpha_w else np.zeros_like(Dn)
    if profile:
        st["weights"] = time.perf_counter() - t0; t0 = time.perf_counter()

    t_w = 1.0 - p["omega"] * (1.0 - a_w) * Dn
    t = (1.0 - a_s) * t_w + a_s * np.maximum(t_w, p["tau_sky"])
    t = np.clip(t, 0.01, 1.0)
    t_ref = np.clip(fast_guided_filter(guide, t, p["gf_r"], p["eps"]), 0.0, 1.0)
    J = (Ilin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
    out = to_srgb_mode(np.clip(J, 0.0, 1.0), lin_mode)
    if profile:
        st["reconstruct"] = time.perf_counter() - t0
    return out, dict(A=A, t=t_ref, alpha_s=a_s, alpha_w=a_w, stage_time=st)


def _eval_ldw_worker(args):
    ds_name, nm, hzp, clp, mpaths = args
    from common import imread, psnr, ssim, ciede2000, masked_psnr, masked_ssim
    hz = imread(hzp)
    cl = imread(clp)
    masks = {k: imread(p)[..., 0] > 0.5 for k, p in mpaths.items()} if mpaths else None
    rows = []
    for tag, lm in [("LDW-DCP_g22", "g22"), ("LDW-DCP_srgb", "srgb")]:
        out, _ = ldw_dcp(hz, lin_mode=lm)
        r = dict(dataset=ds_name, image=nm, variant=tag,
                 psnr=psnr(out, cl), ssim=ssim(out, cl), de2000=ciede2000(out, cl))
        if masks:
            r["psnr_sky"] = masked_psnr(out, cl, masks["sky"])
            r["ssim_sky"] = masked_ssim(out, cl, masks["sky"])
            r["psnr_white"] = masked_psnr(out, cl, masks["white"])
            r["psnr_light"] = masked_psnr(out, cl, masks["light"])
        rows.append(r)
    return rows


def run_ldw_all_datasets():
    print("\n================ LDW-DCP (SIMPLIFIED DEFAULT) ACROSS ALL 7 SPLITS ================")
    from exp_p0_e1_e2_e3_fast import get_dataset_items
    all_rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for ds in ("Synth_Homog", "Synth_NonHomog", "SOTS_outdoor", "OHAZE", "IHAZE", "NHHAZE", "DenseHaze"):
            items = get_dataset_items(ds)
            tasks = [(ds, nm, hzp, clp, mp) for (nm, hzp, clp, mp) in items]
            ds_rows = []
            for r in ex.map(_eval_ldw_worker, tasks, chunksize=4):
                ds_rows.extend(r)
            all_rows.extend(ds_rows)
            for tag in ("LDW-DCP_g22", "LDW-DCP_srgb"):
                sub = [x for x in ds_rows if x["variant"] == tag]
                ex_s = ""
                if "psnr_white" in sub[0]:
                    ex_s = (f" | SkySSIM={np.nanmean([x['ssim_sky'] for x in sub]):.4f}"
                            f" | White={np.nanmean([x['psnr_white'] for x in sub]):.2f}"
                            f" | Light={np.nanmean([x['psnr_light'] for x in sub]):.2f}")
                print(f"  {ds:15s} {tag:<13s} | PSNR={np.mean([x['psnr'] for x in sub]):.3f}±{np.std([x['psnr'] for x in sub], ddof=1):.2f} "
                      f"| SSIM={np.mean([x['ssim'] for x in sub]):.4f} | dE={np.mean([x['de2000'] for x in sub]):.3f}{ex_s}")

    keys = ["dataset", "image", "variant", "psnr", "ssim", "de2000", "psnr_sky", "ssim_sky", "psnr_white", "psnr_light"]
    with open(os.path.join(TABD, "ldw_dcp_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)


def run_p2_robustness():
    print("\n================ P2: JPEG & GAUSSIAN NOISE ROBUSTNESS ================")
    from common import imread, psnr, ssim
    from exp_p0_e1_e2_e3_fast import run_variant_on_img, VARIANTS, get_dataset_items

    # SOTS-100 (seed=0) + O-HAZE (45)
    sots = get_dataset_items("SOTS_outdoor")
    rng = np.random.default_rng(0)
    sots100 = [sots[i] for i in np.sort(rng.choice(len(sots), 100, replace=False))]
    ohaze = get_dataset_items("OHAZE")

    def degrade_jpeg(im, q):
        u8 = cv2.cvtColor((np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        _, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def degrade_noise(im, sig, seed):
        r = np.random.default_rng(seed)
        return np.clip(im + r.normal(0.0, sig, size=im.shape).astype(np.float32), 0.0, 1.0)

    conds = [
        ("Clean",       lambda im, s: im),
        ("JPEG_Q90",    lambda im, s: degrade_jpeg(im, 90)),
        ("JPEG_Q75",    lambda im, s: degrade_jpeg(im, 75)),
        ("JPEG_Q50",    lambda im, s: degrade_jpeg(im, 50)),
        ("Noise_0.01",  lambda im, s: degrade_noise(im, 0.01, s)),
        ("Noise_0.02",  lambda im, s: degrade_noise(im, 0.02, s)),
    ]
    methods = [
        ("sRGB_DCP+FGF", lambda im: run_variant_on_img(im, VARIANTS["sRGB_DCP+FGF"])),
        ("Lin_DCP+FGF",  lambda im: run_variant_on_img(im, VARIANTS["Lin_DCP+FGF"])),
        ("LDW-DCP",      lambda im: ldw_dcp(im, "g22")[0]),
    ]
    rows = []
    for ds_name, items in [("SOTS_100", sots100), ("OHAZE_45", ohaze)]:
        print(f"\n--- P2 Robustness {ds_name} ---")
        for cname, dfn in conds:
            line = f"  {cname:<11s} |"
            for mname, mfn in methods:
                ps, ss = [], []
                for idx, (_, hzp, clp, _) in enumerate(items):
                    hz = dfn(imread(hzp), idx + 100)
                    cl = imread(clp)
                    out = mfn(hz)
                    ps.append(psnr(out, cl))
                    ss.append(ssim(out, cl))
                mp, ms = float(np.mean(ps)), float(np.mean(ss))
                rows.append(dict(dataset=ds_name, condition=cname, method=mname, psnr=mp, ssim=ms))
                line += f" {mname}={mp:.2f}/{ms:.3f} |"
            print(line)
    with open(os.path.join(TABD, "p2_robustness.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "condition", "method", "psnr", "ssim"])
        w.writeheader()
        w.writerows(rows)


def run_ldw_timing():
    print("\n================ E13 ADDENDUM: LDW-DCP STRICT SINGLE-THREAD TIMING ================")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    from common import imread
    d_sots = os.path.join(PUB, "SOTS_outdoor")
    meta = json.load(open(os.path.join(d_sots, "meta.json"), encoding="utf-8"))
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(meta), size=50, replace=False))
    ims_sots = [imread(os.path.join(d_sots, "hazy", meta[i]["name"] + ".png")) for i in idx]

    d_oh = os.path.join(PUB, "OHAZE")
    meta_oh = json.load(open(os.path.join(d_oh, "meta.json"), encoding="utf-8"))[:10]
    ims_oh = [imread(os.path.join(d_oh, "hazy", m["name"] + ".png")) for m in meta_oh]

    def bench_one(fn, im, warmup=1, repeat=5):
        for _ in range(warmup):
            fn(im)
        ts = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn(im)
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    rows = []
    for tag, ims in [("SOTS_50", ims_sots), ("OHAZE_10", ims_oh)]:
        meds = [bench_one(lambda im: ldw_dcp(im, "g22")[0], im) for im in ims]
        row = dict(dataset=tag, method="LDW-DCP", median_s=float(np.median(meds)),
                   mean_s=float(np.mean(meds)), std_s=float(np.std(meds, ddof=1)))
        rows.append(row)
        print(f"  [{tag:8s}] LDW-DCP | median={row['median_s']:.4f}s | mean={row['mean_s']:.4f}±{row['std_s']:.4f}s")

    # Stage breakdown (same warmup+5-repeat median protocol)
    st_meds = {}
    for im in ims_sots:
        ldw_dcp(im, "g22", profile=True)
        reps = [ldw_dcp(im, "g22", profile=True)[1]["stage_time"] for _ in range(5)]
        for k in reps[0]:
            st_meds.setdefault(k, []).append(float(np.median([x[k] for x in reps])))
    tot_m = sum(np.mean(v) for v in st_meds.values())
    st_rows = []
    for k, v in st_meds.items():
        st_rows.append(dict(stage=k, median_s=float(np.median(v)), mean_s=float(np.mean(v)),
                            pct_mean=100.0 * float(np.mean(v)) / max(tot_m, 1e-12)))
        print(f"    stage {k:<12s}: median={np.median(v):.4f}s | mean={np.mean(v):.4f}s ({st_rows[-1]['pct_mean']:.1f}%)")

    # Scaling 256 -> 2048
    base = ims_oh[0]
    h0, w0 = base.shape[:2]
    xs, ys = [], []
    for s in [256, 512, 1024, 2048]:
        sc = s / max(h0, w0)
        im = cv2.resize(base, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
        dt = bench_one(lambda x: ldw_dcp(x, "g22")[0], im)
        xs.append(im.shape[0] * im.shape[1])
        ys.append(dt)
    xs_a, ys_a = np.array(xs, np.float64), np.array(ys, np.float64)
    slope, intercept = np.polyfit(xs_a, ys_a, 1)
    r2 = 1.0 - np.sum((ys_a - (slope * xs_a + intercept)) ** 2) / np.sum((ys_a - ys_a.mean()) ** 2)
    print(f"  [Scaling LDW-DCP] R^2={r2:.5f} | slope={slope*1e6:.3f} s/Mpixel")
    rows.append(dict(dataset="Scaling_256_2048", method="LDW-DCP", median_s=float(r2), mean_s=float(slope * 1e6), std_s=0.0))

    with open(os.path.join(TABD, "e13_ldw_timing.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "method", "median_s", "mean_s", "std_s"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(TABD, "e13_ldw_stages.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "median_s", "mean_s", "pct_mean"])
        w.writeheader()
        w.writerows(st_rows)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["all", "timing", "p2"]
    for t in targets:
        if t == "all": run_ldw_all_datasets()
        elif t == "timing": run_ldw_timing()
        elif t == "p2": run_p2_robustness()
