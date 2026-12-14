# -*- coding: utf-8 -*-
"""P1 Experiments Suite: E8, E9, E11, E12, E13.
Can run individual experiments via CLI args, e.g.:
  python exp_p1_suite.py e8 e9 e11 e12 e13
"""
import os
import sys
import csv
import json
import time
import platform
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from scipy.optimize import minimize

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


def save_csv(path, rows, keys=None):
    if not rows:
        return
    if keys is None:
        keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ===================== E8: Noise Amplification & Halo =====================
def _e8_worker(item):
    nm, hz_path, cl_path, depth_path, sky_path = item
    from common import imread, to_linear, to_srgb, dark_channel, fast_guided_filter, luminance, estimate_A_dcp
    import arp_dcp as M
    from exp_p0_e1_e2_e3_fast import run_variant_on_img, VARIANTS

    hz = imread(hz_path)
    cl = imread(cl_path)
    sky = imread(sky_path)[..., 0] > 0.5
    depth = np.load(depth_path) if depth_path.endswith(".npy") else cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32)

    # Depth discontinuity band: |grad(depth)| large, dilated by radius 7 px, excluding pure deep sky interior
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    edge_core = gmag > np.percentile(gmag[gmag > 0], 85) if np.any(gmag > 0) else (gmag > 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    edge_band = cv2.dilate(edge_core.astype(np.uint8), k) > 0

    # Add known Gaussian sensor noise sigma=0.01 in sRGB to measure noise amplification cleanly
    rng = np.random.default_rng(abs(hash(nm)) % (2**32))
    sigma_in = 0.01
    noise = rng.normal(0.0, sigma_in, size=hz.shape).astype(np.float32)
    hz_noisy = np.clip(hz + noise, 0.0, 1.0)

    methods = [
        ("sRGB_DCP+FGF", VARIANTS["sRGB_DCP+FGF"]),
        ("Lin_DCP+FGF",  VARIANTS["Lin_DCP+FGF"]),
        ("ARP_wo_alpha_s", VARIANTS["ARP_wo_alpha_s"]),
        ("ARP_Full",     VARIANTS["ARP_Full"]),
    ]
    rows = []
    for mname, spec in methods:
        out_clean = run_variant_on_img(hz, spec)
        out_noisy = run_variant_on_img(hz_noisy, spec)
        # Sky noise amplification: std(out_noisy - out_clean) on sky / std(hz_noisy - hz) on sky
        if sky.sum() > 20:
            in_sky_std = float(np.std((hz_noisy - hz)[sky]))
            out_sky_std = float(np.std((out_noisy - out_clean)[sky]))
            amp = out_sky_std / max(in_sky_std, 1e-8)
            sky_res_std = float(np.std((out_clean - cl)[sky]))
        else:
            amp, sky_res_std = float("nan"), float("nan")

        # Halo metrics on depth-edge band:
        # (1) edge-band PSNR, (2) positive overshoot (bright halo) mean & fraction (>+0.08),
        # (3) edge gradient error |grad(out) - grad(gt)|
        if edge_band.sum() > 20:
            diff_e = out_clean[edge_band] - cl[edge_band]
            mse_e = float(np.mean(diff_e ** 2))
            edge_psnr = 10.0 * np.log10(1.0 / max(mse_e, 1e-12))
            lum_diff_e = luminance(out_clean)[edge_band] - luminance(cl)[edge_band]
            overshoot_mean = float(np.mean(np.maximum(lum_diff_e, 0.0)))
            halo_frac = float(np.mean(lum_diff_e > 0.08))
            signed_bias_e = float(np.mean(lum_diff_e))
            edge_mae = float(np.mean(np.abs(diff_e)))
        else:
            edge_psnr = overshoot_mean = halo_frac = signed_bias_e = edge_mae = float("nan")

        rows.append(dict(
            image=nm, method=mname,
            sky_noise_amp=amp, sky_res_std=sky_res_std,
            edge_psnr=edge_psnr, edge_mae=edge_mae,
            edge_overshoot=overshoot_mean, edge_halo_frac=halo_frac,
            edge_signed_bias=signed_bias_e
        ))
    return rows


def run_e8():
    print("\n================ E8: NOISE AMPLIFICATION & HALO METRICS ================")
    d = os.path.join(ROOT, "data", "test")
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    items = []
    for m in meta:
        nm = m["name"]
        dp = os.path.join(d, "depth", nm + ".npy")
        if not os.path.exists(dp):
            dp = os.path.join(d, "depth", nm + ".png")
        items.append((nm, os.path.join(d, "hazy", nm + ".png"),
                      os.path.join(d, "clean", nm + ".png"),
                      dp, os.path.join(d, "masks", "sky", nm + ".png")))
    rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for r in ex.map(_e8_worker, items, chunksize=4):
            rows.extend(r)
    save_csv(os.path.join(TABD, "e8_noise_halo_per_image.csv"), rows)
    by_m = {}
    for r in rows:
        by_m.setdefault(r["method"], []).append(r)
    sum_rows = []
    for m, rs in by_m.items():
        sr = dict(
            method=m, n=len(rs),
            sky_noise_amp=float(np.nanmean([x["sky_noise_amp"] for x in rs])),
            sky_noise_amp_sd=float(np.nanstd([x["sky_noise_amp"] for x in rs], ddof=1)),
            sky_res_std=float(np.nanmean([x["sky_res_std"] for x in rs])),
            edge_psnr=float(np.nanmean([x["edge_psnr"] for x in rs])),
            edge_mae=float(np.nanmean([x["edge_mae"] for x in rs])),
            edge_overshoot=float(np.nanmean([x["edge_overshoot"] for x in rs])),
            edge_halo_frac=float(np.nanmean([x["edge_halo_frac"] for x in rs])),
            edge_signed_bias=float(np.nanmean([x["edge_signed_bias"] for x in rs])),
        )
        sum_rows.append(sr)
        print(f"  {m:<16s} | SkyAmp={sr['sky_noise_amp']:.2f}x±{sr['sky_noise_amp_sd']:.2f} | "
              f"EdgePSNR={sr['edge_psnr']:.2f} dB | Overshoot={sr['edge_overshoot']:.4f} | "
              f"HaloFrac={sr['edge_halo_frac']*100:.1f}%")
    save_csv(os.path.join(TABD, "e8_noise_halo_summary.csv"), sum_rows)


# ===================== E9: Robust A* Stress Test =====================
def run_e9():
    print("\n================ E9: ROBUST A* STRESS TEST ================")
    from common import imread, to_linear, to_srgb, estimate_A_dcp, psnr, ssim
    import arp_dcp as M

    d = os.path.join(ROOT, "data", "test")
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))

    scenarios = [
        ("Clean_Synth_200", None),
        ("Stress_WarmLamp_5pct", dict(area_frac=0.06, color=np.array([1.00, 0.92, 0.65], np.float32), kind="lamp")),
        ("Stress_WhiteCar_8pct", dict(area_frac=0.08, color=np.array([0.98, 0.98, 0.96], np.float32), kind="car")),
        ("Stress_BrightSign_10pct", dict(area_frac=0.10, color=np.array([1.00, 0.85, 0.80], np.float32), kind="car")),
    ]
    rows = []
    for sc_name, cfg in scenarios:
        errs_dcp, errs_rob = [], []
        ps_fast, ps_full = [], []
        rng = np.random.default_rng(42)
        for m in meta:
            nm = m["name"]
            hz = imread(os.path.join(d, "hazy", nm + ".png"))
            cl = imread(os.path.join(d, "clean", nm + ".png"))
            A_true = np.array(m["A"], dtype=np.float32)  # linear A in meta.json!

            hz_lin = to_linear(hz)
            cl_lin = to_linear(cl)
            H, W, _ = hz_lin.shape

            if cfg is not None:
                # Inject bright finite-depth foreground object (e.g. near white car / warm streetlamp)
                # occupying area_frac of pixels (brighter than A_true so it enters top 5% luminance!)
                area = int(H * W * cfg["area_frac"])
                bh = int(np.sqrt(area * 0.5))
                bw = max(area // max(bh, 1), 10)
                y0 = int(H * 0.58)
                y1 = min(H - 4, y0 + bh)
                x0 = int(rng.integers(10, max(11, W - bw - 10)))
                x1 = min(W - 4, x0 + bw)
                t_fg = 0.88  # near foreground (finite depth, little haze)
                if cfg["kind"] == "lamp":
                    # Smooth glow + bright textured lamp housing
                    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
                    rr = np.sqrt(((yy - cy) / max(bh / 2, 1)) ** 2 + ((xx - cx) / max(bw / 2, 1)) ** 2)
                    mask = rr <= 1.0
                    glow = np.clip(1.0 - 0.35 * rr, 0.5, 1.0)[..., None]
                    obj_J = np.clip(cfg["color"][None, None, :] * glow, 0, 1)
                    obj_I = np.clip(obj_J * t_fg + A_true[None, None, :] * (1 - t_fg), 0, 1)
                    hz_lin[y0:y1, x0:x1][mask] = obj_I[mask]
                    cl_lin[y0:y1, x0:x1][mask] = obj_J[mask]
                else:
                    # Bright white car / signboard with subtle internal edges/shading
                    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    tex = 0.94 + 0.06 * np.sin(xx * 0.35) * np.cos(yy * 0.25)
                    obj_J = np.clip(cfg["color"][None, None, :] * tex[..., None], 0, 1)
                    obj_I = np.clip(obj_J * t_fg + A_true[None, None, :] * (1 - t_fg), 0, 1)
                    hz_lin[y0:y1, x0:x1] = obj_I
                    cl_lin[y0:y1, x0:x1] = obj_J

            hz_mod = to_srgb(hz_lin)
            cl_mod = to_srgb(cl_lin)

            A_dcp = np.clip(estimate_A_dcp(hz_lin, 7), 0.05, 1.0)
            A_rob, _ = M.estimate_A_robust(hz_lin, 7, tp=0.85, lam=0.5, qL=0.95, qG=0.20, iters=5)

            errs_dcp.append(float(np.mean(np.abs(A_dcp - A_true))))
            errs_rob.append(float(np.mean(np.abs(A_rob - A_true))))

            out_fast, _ = M.arp_dcp(hz_mod, {"use_robust_A": False})
            out_full, _ = M.arp_dcp(hz_mod, {"use_robust_A": True})
            ps_fast.append(psnr(out_fast, cl_mod))
            ps_full.append(psnr(out_full, cl_mod))

        row = dict(
            scenario=sc_name, n=len(meta),
            dcp_A_mae=float(np.mean(errs_dcp)), dcp_A_p95=float(np.percentile(errs_dcp, 95)),
            rob_A_mae=float(np.mean(errs_rob)), rob_A_p95=float(np.percentile(errs_rob, 95)),
            psnr_fast=float(np.mean(ps_fast)), psnr_full=float(np.mean(ps_full)),
            psnr_gain=float(np.mean(ps_full) - np.mean(ps_fast)),
        )
        rows.append(row)
        print(f"  {sc_name:<24s} | A_MAE: LinDCP={row['dcp_A_mae']:.4f} (p95={row['dcp_A_p95']:.4f}) vs "
              f"RobA*={row['rob_A_mae']:.4f} (p95={row['rob_A_p95']:.4f}) | "
              f"PSNR: Fast={row['psnr_fast']:.3f} vs Full={row['psnr_full']:.3f} ({row['psnr_gain']:+.3f})")
    save_csv(os.path.join(TABD, "e9_robust_A_stress.csv"), rows)


# ===================== E11: Extended tau_sky Sweep & Adaptive Floor =====================
def _e11_worker(args):
    ds_name, nm, hz_path, cl_path, taus = args
    from common import imread, psnr, ssim, to_linear, to_srgb, dark_channel, fast_guided_filter, luminance, saturation, gradient_mag, sigmoid, estimate_A_dcp
    import arp_dcp as M

    hz = imread(hz_path)
    cl = imread(cl_path)
    p = M.DEFAULT
    Ilin = to_linear(hz)
    A, _ = M.estimate_A_robust(Ilin, p["r"], tp=p["tp_est"], lam=p["lam_d"],
                               qL=p["cand_L"], qG=p["cand_G"], iters=p["a_iters"])
    resp = M.perturbation_response(Ilin, A, p["r"], p["tp_list"], eta=p["eta"], sw_thr=p["sw_thr"])
    Dn = dark_channel(Ilin / A[None, None, :], p["r"])
    LA = float(luminance(A[None, None, :])[0, 0])
    Ln = np.clip(luminance(Ilin) / max(LA, 1e-3), 0, 1.6)
    Sat = saturation(Ilin)
    G = gradient_mag(Ilin)
    Sbar = resp["Sbar"]
    c_s = (sigmoid((Dn - p["tau_D"]) / p["s_D"]) * sigmoid((Ln - p["tau_L"]) / p["s_L"])
           * sigmoid((p["tau_G"] - G) / p["s_G"]) * np.exp(-(Sbar / p["tau_S"]) ** 2))
    c_w = (sigmoid((Dn - p["tau_Dw"]) / p["s_Dw"]) * sigmoid((Ln - p["tau_Lw"]) / p["s_Lw"])
           * sigmoid((p["tau_Sat"] - Sat) / p["s_Sat"]) * (1.0 - np.exp(-(Sbar / p["tau_Sw"]) ** 2)))
    guide = luminance(Ilin)
    a_s = np.clip(fast_guided_filter(guide, c_s, p["gf_r"], p["eps"]), 0, 1)
    a_w = np.clip(fast_guided_filter(guide, c_w, p["gf_r"], p["eps"]), 0, 1) * (1 - a_s)
    t_w = 1.0 - p["omega"] * (1 - a_w) * Dn

    out_rows = []
    # Fixed taus
    for tau in taus:
        t = np.clip((1 - a_s) * t_w + a_s * np.maximum(t_w, tau), 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(guide, t, p["gf_r"], p["eps"]), 0.0, 1.0)
        J = (Ilin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
        out = to_srgb(np.clip(J, 0, 1))
        out_rows.append(dict(dataset=ds_name, image=nm, tau_sky=f"{tau:.2f}", psnr=psnr(out, cl), ssim=ssim(out, cl)))

    # Adaptive sky floor: set sky floor to the 75th percentile of non-sky transmission (clipped to [0.25, 0.65])
    non_sky = a_s < 0.2
    if non_sky.sum() > 50:
        tau_adapt = float(np.clip(np.percentile(t_w[non_sky], 50), 0.25, 0.65))
    else:
        tau_adapt = 0.40
    t = np.clip((1 - a_s) * t_w + a_s * np.maximum(t_w, tau_adapt), 0.01, 1.0)
    t_ref = np.clip(fast_guided_filter(guide, t, p["gf_r"], p["eps"]), 0.0, 1.0)
    J = (Ilin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
    out = to_srgb(np.clip(J, 0, 1))
    out_rows.append(dict(dataset=ds_name, image=nm, tau_sky="adaptive_med", psnr=psnr(out, cl), ssim=ssim(out, cl)))
    return out_rows


def run_e11():
    print("\n================ E11: EXTENDED tau_sky SWEEP (0.15 - 0.70 + ADAPTIVE) ================")
    taus = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    from exp_p0_e1_e2_e3_fast import get_dataset_items
    sum_rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for ds in ("SOTS_outdoor", "OHAZE", "IHAZE", "Synth_Homog"):
            items = get_dataset_items(ds)
            tasks = [(ds, nm, hzp, clp, taus) for (nm, hzp, clp, _) in items]
            all_r = []
            for r in ex.map(_e11_worker, tasks, chunksize=4):
                all_r.extend(r)
            by_t = {}
            for r in all_r:
                by_t.setdefault(r["tau_sky"], []).append(r)
            print(f"\n--- E11 {ds} (N={len(items)}) ---")
            for tk in [f"{t:.2f}" for t in taus] + ["adaptive_med"]:
                rs = by_t[tk]
                mp = float(np.mean([x["psnr"] for x in rs]))
                ms = float(np.mean([x["ssim"] for x in rs]))
                sum_rows.append(dict(dataset=ds, n=len(items), tau_sky=tk, psnr=mp, ssim=ms))
                print(f"  tau_sky={tk:<12s} | PSNR={mp:.3f} dB | SSIM={ms:.4f}")
    save_csv(os.path.join(TABD, "e11_tau_sky_extended.csv"), sum_rows)


# ===================== E12: Dense-Haze Ideal Global A Oracle =====================
def _e12_worker(args):
    nm, hz_path, cl_path = args
    from common import imread, psnr, ssim, to_linear, to_srgb, dark_channel, fast_guided_filter, luminance, estimate_A_dcp
    import arp_dcp as M

    hz = imread(hz_path)
    cl = imread(cl_path)
    Ilin = to_linear(hz)
    guide = luminance(Ilin)

    def eval_lin_dcp_A(A_vec):
        A = np.clip(np.asarray(A_vec, np.float32), 0.05, 1.0)
        Dn = dark_channel(Ilin / A[None, None, :], 7)
        t = np.clip(1.0 - 0.95 * Dn, 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(guide, t, 16, 1e-3), 0.0, 1.0)
        J = (Ilin - A[None, None, :]) / np.maximum(t_ref, 0.1)[..., None] + A[None, None, :]
        out = to_srgb(np.clip(J, 0, 1))
        return out

    def eval_arp_A(A_vec):
        A = np.clip(np.asarray(A_vec, np.float32), 0.05, 1.0)
        p = M.DEFAULT
        resp = M.perturbation_response(Ilin, A, p["r"], p["tp_list"], eta=p["eta"], sw_thr=p["sw_thr"])
        Dn = dark_channel(Ilin / A[None, None, :], p["r"])
        LA = float(luminance(A[None, None, :])[0, 0])
        Ln = np.clip(guide / max(LA, 1e-3), 0, 1.6)
        from common import saturation, gradient_mag, sigmoid
        Sat = saturation(Ilin)
        G = gradient_mag(Ilin)
        Sbar = resp["Sbar"]
        c_s = (sigmoid((Dn - p["tau_D"]) / p["s_D"]) * sigmoid((Ln - p["tau_L"]) / p["s_L"])
               * sigmoid((p["tau_G"] - G) / p["s_G"]) * np.exp(-(Sbar / p["tau_S"]) ** 2))
        c_w = (sigmoid((Dn - p["tau_Dw"]) / p["s_Dw"]) * sigmoid((Ln - p["tau_Lw"]) / p["s_Lw"])
               * sigmoid((p["tau_Sat"] - Sat) / p["s_Sat"]) * (1.0 - np.exp(-(Sbar / p["tau_Sw"]) ** 2)))
        a_s = np.clip(fast_guided_filter(guide, c_s, p["gf_r"], p["eps"]), 0, 1)
        a_w = np.clip(fast_guided_filter(guide, c_w, p["gf_r"], p["eps"]), 0, 1) * (1 - a_s)
        t_w = 1.0 - p["omega"] * (1 - a_w) * Dn
        t = np.clip((1 - a_s) * t_w + a_s * np.maximum(t_w, p["tau_sky"]), 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(guide, t, p["gf_r"], p["eps"]), 0.0, 1.0)
        J = (Ilin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
        return to_srgb(np.clip(J, 0, 1))

    # Estimated A
    A_dcp = np.clip(estimate_A_dcp(Ilin, 7), 0.05, 1.0)
    A_rob, _ = M.estimate_A_robust(Ilin, 7, tp=0.85, lam=0.5, qL=0.95, qG=0.20, iters=5)

    out_dcp_est = eval_lin_dcp_A(A_dcp)
    out_arp_est = eval_arp_A(A_rob)

    # Coarse grid + Nelder-Mead oracle search for ideal global A (linear space)
    best_p_dcp, best_A_dcp = -1.0, A_dcp
    # Downsample 4x for fast coarse grid search of A, then refine on full resolution
    cl_s = cv2.resize(cl, (cl.shape[1] // 4, cl.shape[0] // 4), interpolation=cv2.INTER_AREA)
    hz_s = cv2.resize(hz, (hz.shape[1] // 4, hz.shape[0] // 4), interpolation=cv2.INTER_AREA)
    Ilin_s = to_linear(hz_s)
    g_s = luminance(Ilin_s)

    def fast_dcp_psnr(A_vec):
        A = np.clip(np.asarray(A_vec, np.float32), 0.05, 1.0)
        Dn = dark_channel(Ilin_s / A[None, None, :], 3)
        t = np.clip(1.0 - 0.95 * Dn, 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(g_s, t, 8, 1e-3), 0.0, 1.0)
        J = (Ilin_s - A[None, None, :]) / np.maximum(t_ref, 0.1)[..., None] + A[None, None, :]
        return -psnr(to_srgb(np.clip(J, 0, 1)), cl_s)

    # 1D neutral grid + chromatic starts
    cands = [A_dcp, A_rob] + [np.array([v, v, v], np.float32) for v in np.linspace(0.15, 0.95, 9)]
    best_init = min(cands, key=fast_dcp_psnr)
    res_dcp = minimize(fast_dcp_psnr, best_init, method="Nelder-Mead",
                       options=dict(maxiter=80, xatol=0.01, fatol=0.02))
    A_oracle = np.clip(res_dcp.x.astype(np.float32), 0.05, 1.0)

    out_dcp_ora = eval_lin_dcp_A(A_oracle)
    out_arp_ora = eval_arp_A(A_oracle)

    # Also test oracle global A in sRGB space DCP
    g_srgb = luminance(hz)
    def eval_srgb_dcp_A(A_vec):
        A = np.clip(np.asarray(A_vec, np.float32), 0.05, 1.0)
        Dn = dark_channel(hz / A[None, None, :], 7)
        t = np.clip(1.0 - 0.95 * Dn, 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(g_srgb, t, 16, 1e-3), 0.0, 1.0)
        return np.clip((hz - A[None, None, :]) / np.maximum(t_ref, 0.1)[..., None] + A[None, None, :], 0, 1)

    A_srgb_est = np.clip(estimate_A_dcp(hz, 7), 0.05, 1.0)
    out_srgb_est = eval_srgb_dcp_A(A_srgb_est)
    g_ss = luminance(hz_s)
    def fast_srgb_psnr(A_vec):
        A = np.clip(np.asarray(A_vec, np.float32), 0.05, 1.0)
        Dn = dark_channel(hz_s / A[None, None, :], 3)
        t = np.clip(1.0 - 0.95 * Dn, 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(g_ss, t, 8, 1e-3), 0.0, 1.0)
        out = np.clip((hz_s - A[None, None, :]) / np.maximum(t_ref, 0.1)[..., None] + A[None, None, :], 0, 1)
        return -psnr(out, cl_s)
    cands_s = [A_srgb_est] + [np.array([v, v, v], np.float32) for v in np.linspace(0.3, 0.95, 8)]
    res_s = minimize(fast_srgb_psnr, min(cands_s, key=fast_srgb_psnr), method="Nelder-Mead",
                     options=dict(maxiter=80, xatol=0.01, fatol=0.02))
    A_srgb_ora = np.clip(res_s.x.astype(np.float32), 0.05, 1.0)
    out_srgb_ora = eval_srgb_dcp_A(A_srgb_ora)

    return dict(
        image=nm,
        srgb_dcp_est_psnr=psnr(out_srgb_est, cl), srgb_dcp_ora_psnr=psnr(out_srgb_ora, cl),
        lin_dcp_est_psnr=psnr(out_dcp_est, cl),   lin_dcp_ora_psnr=psnr(out_dcp_ora, cl),
        arp_est_psnr=psnr(out_arp_est, cl),       arp_ora_psnr=psnr(out_arp_ora, cl),
        arp_est_ssim=ssim(out_arp_est, cl),       arp_ora_ssim=ssim(out_arp_ora, cl),
    )


def run_e12():
    print("\n================ E12: DENSE-HAZE IDEAL GLOBAL A ORACLE ================")
    from exp_p0_e1_e2_e3_fast import get_dataset_items
    items = get_dataset_items("DenseHaze")
    tasks = [(nm, hzp, clp) for (nm, hzp, clp, _) in items]
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        rows = list(ex.map(_e12_worker, tasks, chunksize=2))
    save_csv(os.path.join(TABD, "e12_densehaze_oracle_A.csv"), rows)
    for k in ("srgb_dcp_est_psnr", "srgb_dcp_ora_psnr", "lin_dcp_est_psnr", "lin_dcp_ora_psnr",
              "arp_est_psnr", "arp_ora_psnr", "arp_est_ssim", "arp_ora_ssim"):
        print(f"  {k:<22s} = {np.mean([r[k] for r in rows]):.4f}")


# ===================== E13: Unified Strict Single-Thread Timing =====================
def run_e13():
    print("\n================ E13: UNIFIED STRICT SINGLE-THREAD TIMING ================")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)

    from common import imread
    import baselines as B
    import arp_dcp as M
    from eval_aodnet import load_aodnet, infer_aodnet
    from exp_p0_e1_e2_e3_fast import run_variant_on_img, VARIANTS

    _AOD = load_aodnet()
    methods = [
        ("sRGB_DCP",        lambda im: B.dcp(im)[0]),
        ("Lin_DCP+FGF",     lambda im: run_variant_on_img(im, VARIANTS["Lin_DCP+FGF"])),
        ("CAP",             lambda im: B.cap(im)[0]),
        ("Haze-Lines",      lambda im: B.hazelines(im)[0]),
        ("BCCR",            lambda im: B.bccr(im)[0]),
        ("AOD-Net(CPU)",    lambda im: infer_aodnet(_AOD, im)),
        ("ARP-DCP_Fast",    lambda im: M.arp_dcp(im, {"use_robust_A": False})[0]),
        ("ARP-DCP_Full",    lambda im: M.arp_dcp(im, {"use_robust_A": True})[0]),
    ]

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
    for tag, ims in (("SOTS_50", ims_sots), ("OHAZE_10", ims_oh)):
        for name, fn in methods:
            meds = [bench_one(fn, im) for im in ims]
            row = dict(dataset=tag, method=name, median_s=float(np.median(meds)),
                       mean_s=float(np.mean(meds)), std_s=float(np.std(meds, ddof=1)))
            rows.append(row)
            print(f"  [{tag:8s}] {name:<15s} | median={row['median_s']:.4f}s | mean={row['mean_s']:.4f}±{row['std_s']:.4f}s")

    # Stage breakdown under SAME warmup+5-repeat median protocol on SOTS_50
    stage_meds = {}
    for im in ims_sots:
        M.arp_dcp(im, {"profile": True})  # warmup
        reps = []
        for _ in range(5):
            _, info = M.arp_dcp(im, {"profile": True})
            reps.append(info["stage_time"])
        for k in reps[0]:
            stage_meds.setdefault(k, []).append(float(np.median([x[k] for x in reps])))
    st_rows = []
    tot_med = sum(np.median(v) for v in stage_meds.values())
    tot_mean = sum(np.mean(v) for v in stage_meds.values())
    print(f"  [Stage breakdown SOTS_50] sum_of_medians={tot_med:.4f}s | sum_of_means={tot_mean:.4f}s")
    for k, v in stage_meds.items():
        st_rows.append(dict(stage=k, median_s=float(np.median(v)), mean_s=float(np.mean(v)),
                            pct_mean=100.0 * float(np.mean(v)) / max(tot_mean, 1e-12)))
        print(f"    {k:<12s}: median={np.median(v):.4f}s | mean={np.mean(v):.4f}s ({st_rows[-1]['pct_mean']:.1f}%)")

    save_csv(os.path.join(TABD, "e13_timing_unified.csv"), rows)
    save_csv(os.path.join(TABD, "e13_timing_stages_unified.csv"), st_rows)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["e8", "e9", "e11", "e12", "e13"]
    for t in targets:
        if t == "e8": run_e8()
        elif t == "e9": run_e9()
        elif t == "e11": run_e11()
        elif t == "e12": run_e12()
        elif t == "e13": run_e13()
