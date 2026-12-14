# -*- coding: utf-8 -*-
"""Final Polish Lightweight Experiments (Part 1 of final checklist):
1. Tuned linear baseline comparison (omega=0.85, r_gf=60, airlight cap) + LDW-DCP (omega=0.85)
   + IPOL-capped DCP across all 5 public datasets (for Table 4).
2. Add Lin_DCP+FGF+SkyFloor0.3 AND default LDW-DCP to:
   - Table 5 (E6 paired Wilcoxon stats vs LDW-DCP)
   - Table 8 (E7 v2 45-image real-region evaluation using saved masks)
   - E8 (200-image synthetic sky noise amplification & depth-edge halo metrics)
3. Strict single-thread CPU timing for:
   - Faithful BCCR (Meng'13) & faithful Haze-Lines (Berman'16) on SOTS-50 & O-HAZE-10
   - Default LDW-DCP radius invariance r in {3, 5, 7, 9, 11, 15} at 1024 px
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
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
MASKD = os.path.join(ROOT, "results", "e7_masks_v2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2 as _cv2
    _cv2.setNumThreads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def dcp_ipol_cap220(img):
    """IPOL/MATLAB capped sRGB DCP: max A capped at 220/255, r=7, omega=0.95, gf_r=60, eps=1e-4."""
    from common import dark_channel, guided_filter, luminance
    dark = dark_channel(img, 7)
    flat = dark.ravel()
    n = max(int(0.001 * flat.size), 1)
    idx = np.argpartition(flat, -n)[-n:]
    px = img.reshape(-1, 3)[idx]
    A = px[np.argmax(px.sum(axis=1))]
    A = np.clip(np.minimum(A, 220.0 / 255.0), 0.05, 1.0)
    t = 1.0 - 0.95 * dark_channel(img / A[None, None, :], 7)
    t_ref = np.maximum(guided_filter(luminance(img), t, 60, 1e-4), 0.1)[..., None]
    return np.clip((img - A[None, None, :]) / t_ref + A[None, None, :], 0.0, 1.0).astype(np.float32)


def lin_dcp_tuned(img, omega=0.95, gf_r=16, eps=1e-3, cap_srgb=None, fast_gf=True):
    """Linear-space DCP (gamma=2.2) with configurable omega, guided filter, and airlight cap."""
    from common import dark_channel, guided_filter, fast_guided_filter, luminance, estimate_A_dcp
    I = np.power(np.clip(img, 0.0, 1.0), 2.2).astype(np.float32)
    A = np.clip(estimate_A_dcp(I, 7), 0.05, 1.0)
    if cap_srgb is not None:
        A = np.minimum(A, float(cap_srgb) ** 2.2)
    Dn = dark_channel(I / A[None, None, :], 7)
    t = np.clip(1.0 - omega * Dn, 0.01, 1.0)
    g = luminance(I)
    t_ref = fast_guided_filter(g, t, gf_r, eps) if fast_gf else guided_filter(g, t, gf_r, eps)
    t_ref = np.clip(t_ref, 0.0, 1.0)
    J = (I - A[None, None, :]) / np.maximum(t_ref, 0.1)[..., None] + A[None, None, :]
    return np.power(np.clip(J, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)


def ldw_dcp_omega(img, omega=0.85, r=7):
    """Default LDW-DCP (gamma=2.2, w/o S, w/o A*) with configurable omega and r."""
    from common import (dark_channel, fast_guided_filter, luminance, saturation,
                        gradient_mag, sigmoid, estimate_A_dcp)
    import arp_dcp as M
    p = M.DEFAULT
    Ilin = np.power(np.clip(img, 0.0, 1.0), 2.2).astype(np.float32)
    A = np.clip(estimate_A_dcp(Ilin, r), 0.05, 1.0)
    Dn = dark_channel(Ilin / A[None, None, :], r)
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
    a_s = np.clip(fast_guided_filter(guide, c_s, p["gf_r"], p["eps"]), 0.0, 1.0)
    a_w = np.clip(fast_guided_filter(guide, c_w, p["gf_r"], p["eps"]), 0.0, 1.0) * (1.0 - a_s)
    t_w = 1.0 - omega * (1.0 - a_w) * Dn
    t = np.clip((1.0 - a_s) * t_w + a_s * np.maximum(t_w, p["tau_sky"]), 0.01, 1.0)
    t_ref = np.clip(fast_guided_filter(guide, t, p["gf_r"], p["eps"]), 0.0, 1.0)
    J = (Ilin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
    return np.power(np.clip(J, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)


# ===================== PART 1: Tuned Lin-DCP + LDW(w=0.85) + IPOL-cap220 =====================
def _part1_worker(args):
    ds, nm, hzp, clp, mode_list = args
    from common import imread, psnr, ssim, ciede2000
    hz = imread(hzp)
    cl = imread(clp)
    rows = []
    for m in mode_list:
        if m == "DCP_IPOL_cap220":
            out = dcp_ipol_cap220(hz)
        elif m == "Lin_DCP_w85":
            out = lin_dcp_tuned(hz, omega=0.85, gf_r=16, eps=1e-3, fast_gf=True)
        elif m == "Lin_DCP_gf60":
            out = lin_dcp_tuned(hz, omega=0.95, gf_r=60, eps=1e-4, fast_gf=False)
        elif m == "Lin_DCP_cap220_gf60":
            out = lin_dcp_tuned(hz, omega=0.95, gf_r=60, eps=1e-4, cap_srgb=220/255.0, fast_gf=False)
        elif m == "Lin_DCP_w85_gf60":
            out = lin_dcp_tuned(hz, omega=0.85, gf_r=60, eps=1e-4, fast_gf=False)
        elif m == "LDW_DCP_w85":
            out = ldw_dcp_omega(hz, omega=0.85)
        else:
            raise ValueError(m)
        rows.append(dict(dataset=ds, image=nm, method=m,
                         psnr=psnr(out, cl), ssim=ssim(out, cl), de2000=ciede2000(out, cl)))
    return rows


def run_part1():
    print("\n================ PART 1: TUNED LIN-DCP, LDW(w=0.85) & IPOL-CAP220 ================")
    from exp_p0_e1_e2_e3_fast import get_dataset_items
    ds_modes = {
        "SOTS_outdoor": ["DCP_IPOL_cap220", "Lin_DCP_w85", "Lin_DCP_gf60", "Lin_DCP_cap220_gf60", "Lin_DCP_w85_gf60", "LDW_DCP_w85"],
        "OHAZE":        ["DCP_IPOL_cap220", "Lin_DCP_w85", "Lin_DCP_gf60", "Lin_DCP_cap220_gf60", "Lin_DCP_w85_gf60", "LDW_DCP_w85"],
        "IHAZE":        ["DCP_IPOL_cap220", "Lin_DCP_w85", "Lin_DCP_gf60", "Lin_DCP_cap220_gf60", "Lin_DCP_w85_gf60", "LDW_DCP_w85"],
        "NHHAZE":       ["DCP_IPOL_cap220"],
        "DenseHaze":    ["DCP_IPOL_cap220"],
    }
    all_rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for ds, mlist in ds_modes.items():
            items = get_dataset_items(ds)
            tasks = [(ds, nm, hzp, clp, mlist) for (nm, hzp, clp, _) in items]
            ds_rows = []
            for r in ex.map(_part1_worker, tasks, chunksize=4):
                ds_rows.extend(r)
            all_rows.extend(ds_rows)
            print(f"\n--- {ds} (N={len(items)}) ---")
            for m in mlist:
                sub = [x for x in ds_rows if x["method"] == m]
                print(f"  {m:<22s} | PSNR={np.mean([x['psnr'] for x in sub]):.3f}±{np.std([x['psnr'] for x in sub], ddof=1):.2f} "
                      f"| SSIM={np.mean([x['ssim'] for x in sub]):.4f} | dE={np.mean([x['de2000'] for x in sub]):.3f}")

    with open(os.path.join(TABD, "final_part1_tuned_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "image", "method", "psnr", "ssim", "de2000"])
        w.writeheader(); w.writerows(all_rows)


# ===================== PART 2: Lin_DCP+SkyFloor0.3 in E6, E7, E8 =====================
def _e7_skyfloor_worker(args):
    ds, nm, hzp, clp, sky_p, white_p = args
    from common import imread, luminance, masked_psnr
    from skimage.color import rgb2lab, deltaE_ciede2000
    from exp_p0_e1_e2_e3_fast import run_variant_on_img, VARIANTS

    hz = imread(hzp); cl = imread(clp)
    sky = cv2.imread(sky_p, cv2.IMREAD_GRAYSCALE) > 127
    white = cv2.imread(white_p, cv2.IMREAD_GRAYSCALE) > 127
    sf, wf = float(sky.mean()), float(white.mean())
    out = np.clip(run_variant_on_img(hz, VARIANTS["Lin_DCP+FGF+SkyFloor0.3"]), 0, 1)
    de = deltaE_ciede2000(rgb2lab(out), rgb2lab(np.clip(cl, 0, 1)))
    L_diff = luminance(out) - luminance(np.clip(cl, 0, 1))
    return dict(
        dataset=ds, image=nm, method="Lin_DCP+SkyFloor0.3",
        sky_psnr=masked_psnr(out, cl, sky) if sf >= 0.01 else float("nan"),
        sky_de=float(de[sky].mean()) if sf >= 0.01 else float("nan"),
        sky_bias=float(L_diff[sky].mean()) if sf >= 0.01 else float("nan"),
        white_psnr=masked_psnr(out, cl, white) if wf >= 0.0025 else float("nan"),
        white_de=float(de[white].mean()) if wf >= 0.0025 else float("nan"),
        white_bias=float(L_diff[white].mean()) if wf >= 0.0025 else float("nan"),
    )


def _e8_extra_worker(item):
    nm, hz_path, cl_path, depth_path, sky_path = item
    from common import imread, luminance
    from exp_p0_e1_e2_e3_fast import run_variant_on_img, VARIANTS

    hz = imread(hz_path); cl = imread(cl_path)
    sky = imread(sky_path)[..., 0] > 0.5
    depth = np.load(depth_path) if depth_path.endswith(".npy") else cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    edge_core = gmag > np.percentile(gmag[gmag > 0], 85) if np.any(gmag > 0) else (gmag > 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    edge_band = cv2.dilate(edge_core.astype(np.uint8), k) > 0

    rng = np.random.default_rng(abs(hash(nm)) % (2**32))
    noise = rng.normal(0.0, 0.01, size=hz.shape).astype(np.float32)
    hz_noisy = np.clip(hz + noise, 0.0, 1.0)

    LDW_SPEC = dict(kind="arp", lin_mode="g22", s_mode="none", use_robust_A=False, use_alpha_w=True, use_alpha_s=True)
    methods = [
        ("Lin_DCP+SkyFloor0.3", VARIANTS["Lin_DCP+FGF+SkyFloor0.3"]),
        ("LDW-DCP_Default",     LDW_SPEC),
    ]
    rows = []
    for mname, spec in methods:
        out_clean = run_variant_on_img(hz, spec)
        out_noisy = run_variant_on_img(hz_noisy, spec)
        in_std = float(np.std((hz_noisy - hz)[sky]))
        out_std = float(np.std((out_noisy - out_clean)[sky]))
        amp = out_std / max(in_std, 1e-8)
        diff_e = out_clean[edge_band] - cl[edge_band]
        edge_psnr = 10.0 * np.log10(1.0 / max(float(np.mean(diff_e ** 2)), 1e-12))
        lum_diff_e = luminance(out_clean)[edge_band] - luminance(cl)[edge_band]
        overshoot = float(np.mean(np.maximum(lum_diff_e, 0.0)))
        halo_frac = float(np.mean(lum_diff_e > 0.08))
        rows.append(dict(image=nm, method=mname, sky_noise_amp=amp,
                         edge_psnr=edge_psnr, edge_overshoot=overshoot, edge_halo_frac=halo_frac))
    return rows


def run_part2():
    print("\n================ PART 2: Lin_DCP+SkyFloor0.3 IN E6, E7, E8 ================")
    # 2a. E6 Wilcoxon: LDW-DCP_g22 vs Lin_DCP+FGF+SkyFloor0.3 AND vs DCP_IPOL_cap220
    ldw_rows = list(csv.DictReader(open(os.path.join(TABD, "ldw_dcp_per_image.csv"), encoding="utf-8")))
    p0_rows = list(csv.DictReader(open(os.path.join(TABD, "p0_e1_e4_per_image.csv"), encoding="utf-8")))
    p1_rows = list(csv.DictReader(open(os.path.join(TABD, "final_part1_tuned_per_image.csv"), encoding="utf-8")))

    ldw_map = {}
    for r in ldw_rows:
        if r["variant"] == "LDW-DCP_g22":
            ldw_map.setdefault(r["dataset"], {})[r["image"]] = float(r["psnr"])
    sf_map = {}
    for r in p0_rows:
        if r["variant"] == "Lin_DCP+FGF+SkyFloor0.3":
            sf_map.setdefault(r["dataset"], {})[r["image"]] = float(r["psnr"])
    ipol_map = {}
    for r in p1_rows:
        if r["method"] == "DCP_IPOL_cap220":
            ipol_map.setdefault(r["dataset"], {})[r["image"]] = float(r["psnr"])

    def boot_ci(d):
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(d), size=(10000, len(d)))
        ms = d[idx].mean(axis=1)
        return float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))

    print("\n--- E6 Wilcoxon: LDW-DCP vs Lin_DCP+SkyFloor0.3 & IPOL-cap220 ---")
    e6_add = []
    for ds in ("SOTS_outdoor", "OHAZE", "IHAZE", "NHHAZE", "DenseHaze"):
        for bname, bmap in [("Lin_DCP+SkyFloor0.3", sf_map[ds]), ("DCP_IPOL_cap220", ipol_map[ds])]:
            imgs = sorted(set(ldw_map[ds]) & set(bmap))
            ov = np.array([ldw_map[ds][i] for i in imgs])
            bv = np.array([bmap[i] for i in imgs])
            diff = ov - bv
            lo, hi = boot_ci(diff)
            _, pval = wilcoxon(diff)
            win = float(np.mean(ov > bv))
            e6_add.append(dict(dataset=ds, baseline=bname, diff=float(diff.mean()), ci_lo=lo, ci_hi=hi, p=float(pval), win=win))
            print(f"  {ds:13s} vs {bname:<20s} | diff={diff.mean():+.3f} [{lo:+.3f},{hi:+.3f}] | p={pval:.2e} | win={win*100:.1f}%")
    with open(os.path.join(TABD, "final_part2_e6_add.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(e6_add[0].keys()))
        w.writeheader(); w.writerows(e6_add)

    # 2b. E7 v2 for Lin_DCP+SkyFloor0.3 on exact saved 45 masks
    e7_prev = list(csv.DictReader(open(os.path.join(TABD, "e7_v2_real_regions_per_image.csv"), encoding="utf-8")))
    pairs = sorted({(r["dataset"], r["image"]) for r in e7_prev})
    tasks = []
    for ds, nm in pairs:
        d = os.path.join(PUB, ds)
        tasks.append((ds, nm, os.path.join(d, "hazy", nm + ".png"), os.path.join(d, "clean", nm + ".png"),
                      os.path.join(MASKD, f"{ds}_{nm}_sky.png"), os.path.join(MASKD, f"{ds}_{nm}_white.png")))
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        sf_e7 = list(ex.map(_e7_skyfloor_worker, tasks, chunksize=2))
    print("\n--- E7 v2 Lin_DCP+SkyFloor0.3 (45 saved masks) ---")
    for ds in ("SOTS_outdoor", "OHAZE", "IHAZE", "ALL_45"):
        rs = [r for r in sf_e7 if ds == "ALL_45" or r["dataset"] == ds]
        sp = [r["sky_psnr"] for r in rs if not np.isnan(r["sky_psnr"])]
        wp = [r["white_psnr"] for r in rs if not np.isnan(r["white_psnr"])]
        print(f"  {ds:13s} | Sky(n={len(sp):2d}): PSNR={np.mean(sp) if sp else float('nan'):5.2f} "
              f"dE={np.nanmean([r['sky_de'] for r in rs]) if sp else float('nan'):5.2f} "
              f"bias={np.nanmean([r['sky_bias'] for r in rs]) if sp else float('nan'):+.3f} "
              f"| White(n={len(wp):2d}): PSNR={np.mean(wp):5.2f} "
              f"dE={np.nanmean([r['white_de'] for r in rs]):5.2f} "
              f"bias={np.nanmean([r['white_bias'] for r in rs]):+.3f}")
    with open(os.path.join(TABD, "final_part2_e7_skyfloor.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sf_e7[0].keys()))
        w.writeheader(); w.writerows(sf_e7)

    # 2c. E8 for Lin_DCP+SkyFloor0.3 and LDW-DCP_Default
    d = os.path.join(ROOT, "data", "test")
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    items = []
    for m in meta:
        nm = m["name"]
        dp = os.path.join(d, "depth", nm + ".npy")
        if not os.path.exists(dp):
            dp = os.path.join(d, "depth", nm + ".png")
        items.append((nm, os.path.join(d, "hazy", nm + ".png"), os.path.join(d, "clean", nm + ".png"),
                      dp, os.path.join(d, "masks", "sky", nm + ".png")))
    e8_rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for rs in ex.map(_e8_extra_worker, items, chunksize=4):
            e8_rows.extend(rs)
    print("\n--- E8 Extended (Lin_DCP+SkyFloor0.3 & LDW-DCP_Default) ---")
    for m in ("Lin_DCP+SkyFloor0.3", "LDW-DCP_Default"):
        sub = [x for x in e8_rows if x["method"] == m]
        print(f"  {m:<22s} | SkyAmp={np.mean([x['sky_noise_amp'] for x in sub]):.2f}x±{np.std([x['sky_noise_amp'] for x in sub], ddof=1):.2f} "
              f"| EdgePSNR={np.mean([x['edge_psnr'] for x in sub]):.2f} dB "
              f"| Overshoot={np.mean([x['edge_overshoot'] for x in sub]):.4f} "
              f"| HaloFrac={np.mean([x['edge_halo_frac'] for x in sub])*100:.1f}%")
    with open(os.path.join(TABD, "final_part2_e8_extra.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(e8_rows[0].keys()))
        w.writeheader(); w.writerows(e8_rows)


# ===================== PART 3: Strict Single-Thread Timing (Faithful BCCR + LDW radius) =====================
def run_part3_timing():
    print("\n================ PART 3: STRICT SINGLE-THREAD TIMING (FAITHFUL BCCR/HL + LDW RADIUS) ================")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    from common import imread
    from exp_e5_e10 import bccr_official_port, hazelines_official_port

    d_sots = os.path.join(PUB, "SOTS_outdoor")
    meta = json.load(open(os.path.join(d_sots, "meta.json"), encoding="utf-8"))
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(meta), size=50, replace=False))
    ims_sots = [imread(os.path.join(d_sots, "hazy", meta[i]["name"] + ".png")) for i in idx]

    d_oh = os.path.join(PUB, "OHAZE")
    meta_oh = json.load(open(os.path.join(d_oh, "meta.json"), encoding="utf-8"))[:10]
    ims_oh = [imread(os.path.join(d_oh, "hazy", m["name"] + ".png")) for m in meta_oh]

    def bench_one(fn, im, warmup=1, repeat=3):
        for _ in range(warmup):
            fn(im)
        ts = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn(im)
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    rows = []
    # 3a. LDW-DCP radius invariance r in {3, 5, 7, 9, 11, 15} at 1024 px (O-HAZE #01)
    base_im = ims_oh[0]
    print("--- LDW-DCP radius scan at 1024 px (1 warmup + 5 repeats) ---")
    for r in [3, 5, 7, 9, 11, 15]:
        dt = bench_one(lambda im, rr=r: ldw_dcp_omega(im, omega=0.95, r=rr), base_im, warmup=1, repeat=5)
        rows.append(dict(kind="ldw_radius", tag=f"r={r}", median_s=dt, mean_s=dt, std_s=0.0))
        print(f"  LDW-DCP r={r:2d} | time={dt:.4f}s")

    # 3b. Faithful BCCR & Faithful Haze-Lines (1 global warmup + 1 timed pass per frame across all 50 SOTS & 10 O-HAZE)
    for tag, ims in [("SOTS_50", ims_sots), ("OHAZE_10", ims_oh)]:
        for mname, fn in [("BCCR_Faithful", bccr_official_port), ("HazeLines_Faithful", hazelines_official_port)]:
            fn(ims[0])  # global warmup
            ts = []
            for im in ims:
                t0 = time.perf_counter()
                fn(im)
                ts.append(time.perf_counter() - t0)
            row = dict(kind="timing", tag=f"{tag}_{mname}", median_s=float(np.median(ts)),
                       mean_s=float(np.mean(ts)), std_s=float(np.std(ts, ddof=1)))
            rows.append(row)
            print(f"  [{tag:8s}] {mname:<20s} | median={row['median_s']:.4f}s | mean={row['mean_s']:.4f}±{row['std_s']:.4f}s")

    with open(os.path.join(TABD, "final_part3_timing.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "tag", "median_s", "mean_s", "std_s"])
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    run_part1()
    run_part2()
    run_part3_timing()
    print("\nALL FINAL POLISH EXPERIMENTS DONE!")
