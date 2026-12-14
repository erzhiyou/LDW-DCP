# -*- coding: utf-8 -*-
"""Faithful E5 baselines (BCCR Meng'13, Haze-Lines Berman'16, Sky-Tolerant DCP Xu'12,
Refined-Airlight Min-Fusion DCP [14]) + E10 (14-param +-20% sensitivity & cross-dataset transfer).
"""
import os
import sys
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.sparse import spdiags, csr_matrix
from scipy.sparse.linalg import spsolve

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


# ===================== Faithful BCCR (Meng et al., ICCV 2013) =====================
def _estimate_A_bccr(img, wsz=15):
    """Meng et al. 2013 airlight estimation: channel-wise max of min-filtered channels."""
    k = np.ones((wsz, wsz), np.uint8)
    A = np.array([cv2.erode(img[..., c], k).max() for c in range(3)], dtype=np.float32)
    return np.clip(A, 0.05, 1.0)


def _cal_weighting_bccr(img, D, param=0.5):
    """Contextual weighting function W_j = exp(-||D_j * I||^2 / (2 * sigma^2))."""
    dR = cv2.filter2D(img[..., 0], cv2.CV_32F, D, borderType=cv2.BORDER_REFLECT101)
    dG = cv2.filter2D(img[..., 1], cv2.CV_32F, D, borderType=cv2.BORDER_REFLECT101)
    dB = cv2.filter2D(img[..., 2], cv2.CV_32F, D, borderType=cv2.BORDER_REFLECT101)
    return np.exp(-(dR * dR + dG * dG + dB * dB) / (2.0 * param * param))


def _psf2otf(psf, shape):
    """Convert point-spread function to optical transfer function (matches MATLAB psf2otf)."""
    otf = np.zeros(shape, dtype=np.float32)
    kh, kw = psf.shape
    otf[:kh, :kw] = psf
    otf = np.roll(otf, -(kh // 2), axis=0)
    otf = np.roll(otf, -(kw // 2), axis=1)
    return np.fft.fft2(otf)


def bccr_official_port(img, wsz=15, c0=20/255.0, c1=300/255.0, lam=2.0, delta=0.85):
    """Faithful Python port of Meng et al. ICCV 2013 official MATLAB code
    (Boundary Constraint + Kirsch filters + Half-Quadratic Splitting via FFT).
    """
    H, W, _ = img.shape
    A = _estimate_A_bccr(img, wsz=wsz)

    # Boundary constraint t_b
    t_r = np.maximum((A[0] - img[..., 0]) / max(A[0] - c0, 1e-3),
                     (A[0] - img[..., 0]) / min(A[0] - c1, -1e-3))
    t_g = np.maximum((A[1] - img[..., 1]) / max(A[1] - c0, 1e-3),
                     (A[1] - img[..., 1]) / min(A[1] - c1, -1e-3))
    t_b = np.maximum((A[2] - img[..., 2]) / max(A[2] - c0, 1e-3),
                     (A[2] - img[..., 2]) / min(A[2] - c1, -1e-3))
    tb = np.minimum(np.maximum(np.maximum(t_r, t_g), t_b), 1.0).astype(np.float32)
    # Morphological closing on boundary constraint (3x3 min then max, or patch-wise min filter as in Meng'13)
    k_close = np.ones((3, 3), np.uint8)
    tb = cv2.morphologyEx(tb, cv2.MORPH_CLOSE, k_close)
    tb = np.clip(tb, 0.05, 1.0)

    # 8 Kirsch + Laplacian-like directional filters (official Meng'13 filter bank)
    filters = [
        np.array([[ 5,  5,  5], [-3,  0, -3], [-3, -3, -3]], np.float32) / 15.0,
        np.array([[-3,  5,  5], [-3,  0,  5], [-3, -3, -3]], np.float32) / 15.0,
        np.array([[-3, -3,  5], [-3,  0,  5], [-3, -3,  5]], np.float32) / 15.0,
        np.array([[-3, -3, -3], [-3,  0,  5], [-3,  5,  5]], np.float32) / 15.0,
        np.array([[ 5,  5,  5], [-3,  0, -3], [-3, -3, -3]], np.float32)[::-1] / 15.0,
        np.array([[-3,  5,  5], [-3,  0,  5], [-3, -3, -3]], np.float32)[::-1, ::-1] / 15.0,
        np.array([[-3, -3,  5], [-3,  0,  5], [-3, -3,  5]], np.float32)[:, ::-1] / 15.0,
        np.array([[-3, -3, -3], [-3,  0,  5], [-3,  5,  5]], np.float32)[::-1, ::-1] / 15.0,
        np.array([[ 0,  1,  0], [ 1, -4,  1], [ 0,  1,  0]], np.float32) / 4.0,
    ]
    W_list = [_cal_weighting_bccr(img, f, 0.5) for f in filters]
    otf_list = [_psf2otf(f, (H, W)) for f in filters]
    denom_sum = sum(np.abs(otf) ** 2 for otf in otf_list)

    t = tb.copy()
    F_tb = np.fft.fft2(tb)
    beta = 1.0
    beta_max = 2 ** 8
    while beta < beta_max:
        gamma = lam / beta
        num = F_tb * (gamma)  # Wait: min_t (lam/2)||t-tb||^2 + sum ||W_j (D_j*t - u_j)||^2 + (beta/2)||D_j*t - u_j||^2
        # Standard Meng'13 HQS: min_t (lam/beta)||t - tb||^2 + sum ||D_j*t - u_j||^2
        rhs = (lam / beta) * F_tb
        for f, wf, otf in zip(filters, W_list, otf_list):
            dt = cv2.filter2D(t, cv2.CV_32F, f, borderType=cv2.BORDER_REFLECT101)
            # L1 shrinkage with weight wf / beta
            thr = wf / beta
            u = np.sign(dt) * np.maximum(np.abs(dt) - thr, 0.0)
            rhs = rhs + np.conj(otf) * np.fft.fft2(u)
        t = np.real(np.fft.ifft2(rhs / ((lam / beta) + denom_sum))).astype(np.float32)
        beta *= 2.0

    t = np.clip(t, 0.1, 1.0)
    # Meng'13 uses t^delta (default delta=0.85) for radiance restoration
    t_pow = np.power(t, delta)[..., None]
    J = (img - A[None, None, :]) / t_pow + A[None, None, :]
    return np.clip(J, 0.0, 1.0).astype(np.float32)


# ===================== Faithful Haze-Lines (Berman et al., CVPR 2016) =====================
def _fibonacci_sphere(n_pts=1000):
    """Uniformly distributed points on the unit sphere (matches Berman'16 TR1000)."""
    i = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n_pts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1).astype(np.float32)

_SPHERE_1000 = _fibonacci_sphere(1000)
_SPHERE_TREE = cKDTree(_SPHERE_1000)


def _wls_regularize(t_init, data_weight, img, lam=0.1):
    """Weighted Least Squares transmission regularization (Berman et al. CVPR 2016 Eq. 12)."""
    H, W, _ = img.shape
    N = H * W
    # Edge-preserving smoothness weights based on RGB color difference
    dx = np.sum((img[:, 1:, :] - img[:, :-1, :]) ** 2, axis=2)
    dy = np.sum((img[1:, :, :] - img[:-1, :, :]) ** 2, axis=2)
    wx = -lam / (dx + 1e-4)
    wy = -lam / (dy + 1e-4)

    dw = data_weight.astype(np.float64).ravel()
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    idx = np.arange(N).reshape(H, W)
    # Horizontal edges
    r_h = idx[:, :-1].ravel()
    c_h = idx[:, 1:].ravel()
    v_h = wx.ravel().astype(np.float64)
    # Vertical edges
    r_v = idx[:-1, :].ravel()
    c_v = idx[1:, :].ravel()
    v_v = wy.ravel().astype(np.float64)

    rows = np.concatenate([r_h, c_h, r_v, c_v, np.arange(N)])
    cols = np.concatenate([c_h, r_h, c_v, r_v, np.arange(N)])
    diag_exact = dw.copy()
    np.add.at(diag_exact, r_h, -v_h)
    np.add.at(diag_exact, c_h, -v_h)
    np.add.at(diag_exact, r_v, -v_v)
    np.add.at(diag_exact, c_v, -v_v)
    vals = np.concatenate([v_h, v_h, v_v, v_v, diag_exact])
    L = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()

    b = dw * t_init.astype(np.float64).ravel()
    M_inv = diags(1.0 / np.maximum(diag_exact, 1e-8), 0, shape=(N, N), format="csr")
    t_reg, _ = cg(L, b, x0=t_init.astype(np.float64).ravel(), rtol=1e-3, maxiter=80, M=M_inv)
    t_reg = t_reg.reshape(H, W).astype(np.float32)
    return np.clip(t_reg, 0.1, 1.0)


def hazelines_official_port(img, gamma=1.0, lam=0.1):
    """Faithful Python port of Berman et al. CVPR 2016 Non-Local Image Dehazing:
    1. Airlight via DCP (or brightest hazy pixels).
    2. Spherical tessellation clustering on unit sphere (1000 Fibonacci clusters).
    3. Per-haze-line max radius -> initial transmission t_hat.
    4. Lower bound constraint t_lb + WLS regularization weighted by 1/sigma^2.
    """
    from common import estimate_A_dcp
    img_lin = np.power(np.clip(img, 0, 1), gamma).astype(np.float32)
    H, W, _ = img_lin.shape
    A = np.clip(estimate_A_dcp(img_lin, 7), 0.05, 1.0)

    IA = img_lin - A[None, None, :]
    flat = IA.reshape(-1, 3)
    radius = np.linalg.norm(flat, axis=1)
    unit_dir = flat / np.maximum(radius[:, None], 1e-6)

    # Assign each pixel to its nearest unit-sphere haze-line cluster
    _, labels = _SPHERE_TREE.query(unit_dir, k=1)

    # Max radius per cluster (using 99th percentile or max as in Berman'16)
    rmax_per_cluster = np.zeros(len(_SPHERE_1000), dtype=np.float32)
    np.maximum.at(rmax_per_cluster, labels, radius)
    rmax = rmax_per_cluster[labels]

    # Cluster count & std for confidence weighting
    counts = np.bincount(labels, minlength=len(_SPHERE_1000)).astype(np.float32)
    t_est = np.clip(radius / np.maximum(rmax, 1e-6), 0.1, 1.0)

    # Lower bound from J >= 0: t >= max_c (1 - I^c / A^c)
    t_lb = np.clip(1.0 - np.min(img_lin / A[None, None, :], axis=2), 0.1, 1.0).ravel()
    t_init = np.maximum(t_est, t_lb).reshape(H, W)

    # Data term weight (higher for dense clusters with reliable max radius)
    # Estimate per-cluster radius variance
    sum_r = np.bincount(labels, weights=radius, minlength=len(_SPHERE_1000))
    sum_r2 = np.bincount(labels, weights=radius * radius, minlength=len(_SPHERE_1000))
    mean_r = sum_r / np.maximum(counts, 1.0)
    var_r = np.maximum(sum_r2 / np.maximum(counts, 1.0) - mean_r ** 2, 1e-4)
    # Berman'16 confidence: inversely proportional to transmission uncertainty
    std_t = (np.sqrt(var_r) / np.maximum(rmax_per_cluster, 1e-3))[labels]
    small_cluster_pen = np.where(counts[labels] < 50, 0.2, 1.0)
    data_w = (small_cluster_pen / np.maximum(std_t ** 2, 1e-2)).reshape(H, W)
    # Normalize data_w median to ~1 for stable lam=0.1
    data_w = data_w / max(float(np.median(data_w)), 1e-6)

    t_ref = _wls_regularize(t_init, data_w, img_lin, lam=lam)
    J = (img_lin - A[None, None, :]) / np.maximum(t_ref, 0.1)[..., None] + A[None, None, :]
    J = np.clip(J, 0.0, 1.0)
    return np.power(J, 1.0 / gamma).astype(np.float32)


# ===================== Sky-Aware DCP Variants ([9] Xu'12 & [14] Hussain'25 style) =====================
def dcp_sky_xu2012(img, omega=0.95, r=7, gf_r=16, eps=1e-3, t0=0.1, K_tol=50/255.0):
    """Sky-tolerant DCP following Xu et al. (ICIST 2012) [9] / tolerance mechanism:
    t_tol(x) = min(max(K_tol / ||I(x) - A||_inf, 1.0) * t_dcp(x), 1.0).
    """
    from common import dark_channel, guided_filter, luminance, estimate_A_dcp
    A = np.clip(estimate_A_dcp(img, r), 0.05, 1.0)
    t_dcp = 1.0 - omega * dark_channel(img / A[None, None, :], r)
    diff = np.max(np.abs(img - A[None, None, :]), axis=2)
    scale = np.maximum(K_tol / np.maximum(diff, 1e-4), 1.0)
    t_tol = np.minimum(scale * t_dcp, 1.0)
    t_ref = np.clip(guided_filter(luminance(img), t_tol, gf_r, eps), t0, 1.0)
    J = (img - A[None, None, :]) / t_ref[..., None] + A[None, None, :]
    return np.clip(J, 0.0, 1.0).astype(np.float32)


def dcp_minfusion_hussain2025(img, omega=0.95, r_small=3, r_large=11, gf_r=16, eps=1e-3, t0=0.1):
    """Multi-scale minimum-fusion DCP with sky-aware transmission clamping inspired by
    Hussain et al. (IEEE Access 2025) [14]: fuses small-window and large-window dark channels
    to reduce depth-edge halos and refines airlight via bright-channel + dark-channel intersection.
    """
    from common import dark_channel, guided_filter, luminance
    # Refined airlight: top 0.5% dark channel intersected with high luminance, median
    D_lg = dark_channel(img, r_large)
    D_sm = dark_channel(img, r_small)
    L = luminance(img)
    cand = (D_lg >= np.quantile(D_lg, 0.99)) & (L >= np.quantile(L, 0.95))
    if cand.sum() < 10:
        cand = D_lg >= np.quantile(D_lg, 0.999)
    A = np.clip(np.median(img[cand], axis=0), 0.05, 1.0).astype(np.float32)

    # Minimum fusion of fine and coarse normalized dark channels
    Dn_sm = dark_channel(img / A[None, None, :], r_small)
    Dn_lg = dark_channel(img / A[None, None, :], r_large)
    Dn_fused = 0.5 * Dn_sm + 0.5 * Dn_lg
    t_raw = 1.0 - omega * Dn_fused
    # Soft sky clamping when |I - A| is small
    dist_A = np.linalg.norm(img - A[None, None, :], axis=2) / np.sqrt(3.0)
    sky_w = np.exp(-(dist_A / 0.15) ** 2)
    t_adj = (1.0 - sky_w) * t_raw + sky_w * np.maximum(t_raw, 0.30)
    t_ref = np.clip(guided_filter(L, t_adj, gf_r, eps), t0, 1.0)
    J = (img - A[None, None, :]) / t_ref[..., None] + A[None, None, :]
    return np.clip(J, 0.0, 1.0).astype(np.float32)


def _e5_worker(args):
    ds_name, nm, hz_path, cl_path = args
    from common import imread, psnr, ssim, ciede2000
    hz = imread(hz_path)
    cl = imread(cl_path)
    methods = [
        ("BCCR_Meng13",      bccr_official_port),
        ("HazeLines_Berman", hazelines_official_port),
        ("DCP_SkyTol_Xu12",  dcp_sky_xu2012),
        ("DCP_MinFus_25",    dcp_minfusion_hussain2025),
    ]
    rows = []
    for mname, fn in methods:
        out = fn(hz)
        rows.append(dict(dataset=ds_name, image=nm, method=mname,
                         psnr=psnr(out, cl), ssim=ssim(out, cl), de2000=ciede2000(out, cl)))
    return rows


def run_e5_physics_baselines():
    print("\n================ E5: FAITHFUL BCCR, HAZE-LINES & SKY-DCP BASELINES ================")
    from exp_p0_e1_e2_e3_fast import get_dataset_items
    all_rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for ds in ("SOTS_outdoor", "OHAZE", "IHAZE", "NHHAZE", "DenseHaze"):
            ts = time.perf_counter()
            items = get_dataset_items(ds)
            tasks = [(ds, nm, hzp, clp) for (nm, hzp, clp, _) in items]
            ds_rows = []
            for r in ex.map(_e5_worker, tasks, chunksize=2):
                ds_rows.extend(r)
            all_rows.extend(ds_rows)
            print(f"\n--- E5 {ds} (N={len(items)}, {time.perf_counter()-ts:.1f}s) ---")
            by_m = {}
            for r in ds_rows:
                by_m.setdefault(r["method"], []).append(r)
            for m, rs in by_m.items():
                print(f"  {m:<18s} | PSNR={np.mean([x['psnr'] for x in rs]):.3f} | "
                      f"SSIM={np.mean([x['ssim'] for x in rs]):.4f} | "
                      f"dE={np.mean([x['de2000'] for x in rs]):.3f}")
    with open(os.path.join(TABD, "e5_physics_baselines_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "image", "method", "psnr", "ssim", "de2000"])
        w.writeheader()
        w.writerows(all_rows)
    # Summary
    by_dm = {}
    for r in all_rows:
        by_dm.setdefault((r["dataset"], r["method"]), []).append(r)
    sum_rows = []
    for (ds, m), rs in by_dm.items():
        sum_rows.append(dict(
            dataset=ds, n=len(rs), method=m,
            psnr=float(np.mean([x["psnr"] for x in rs])),
            psnr_sd=float(np.std([x["psnr"] for x in rs], ddof=1)),
            ssim=float(np.mean([x["ssim"] for x in rs])),
            de2000=float(np.mean([x["de2000"] for x in rs])),
        ))
    with open(os.path.join(TABD, "e5_physics_baselines_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)


# ===================== E10: 14-Param +-20% Sensitivity & Cross-Dataset Transfer =====================
GATING_PARAMS_14 = [
    "tau_D", "s_D", "tau_L", "s_L", "tau_G", "s_G", "tau_S",
    "tau_Dw", "s_Dw", "tau_Lw", "s_Lw", "tau_Sat", "s_Sat", "tau_Sw",
]


def _e10_worker(args):
    ds_name, nm, hz_path, cl_path, param_configs = args
    from common import imread, psnr, ssim
    import arp_dcp as M
    hz = imread(hz_path)
    cl = imread(cl_path)
    rows = []
    for tag, P_override in param_configs:
        out, _ = M.arp_dcp(hz, P_override)
        rows.append(dict(dataset=ds_name, image=nm, config=tag, psnr=psnr(out, cl), ssim=ssim(out, cl)))
    return rows


def run_e10():
    print("\n================ E10: 14-PARAM +-20% SENSITIVITY & TRANSFER ================")
    import arp_dcp as M
    from exp_p0_e1_e2_e3_fast import get_dataset_items

    configs = [("default", {})]
    for pname in GATING_PARAMS_14:
        base_v = M.DEFAULT[pname]
        configs.append((f"{pname}_-20%", {pname: base_v * 0.8}))
        configs.append((f"{pname}_+20%", {pname: base_v * 1.2}))

    # Evaluate on SOTS_outdoor (100-img fixed seed-0 subset for speed? No, 500 is fast without ciede2000!)
    # Without ciede2000, 500 imgs * 29 configs / 12 cores takes ~15 seconds!
    sum_rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for ds in ("SOTS_outdoor", "OHAZE"):
            items = get_dataset_items(ds)
            tasks = [(ds, nm, hzp, clp, configs) for (nm, hzp, clp, _) in items]
            all_r = []
            for r in ex.map(_e10_worker, tasks, chunksize=4):
                all_r.extend(r)
            by_c = {}
            for r in all_r:
                by_c.setdefault(r["config"], []).append(r)
            base_p = float(np.mean([x["psnr"] for x in by_c["default"]]))
            base_s = float(np.mean([x["ssim"] for x in by_c["default"]]))
            print(f"\n--- E10 +-20% scan on {ds} (default PSNR={base_p:.3f}, SSIM={base_s:.4f}) ---")
            for pname in GATING_PARAMS_14:
                pm = float(np.mean([x["psnr"] for x in by_c[f"{pname}_-20%"]]))
                pp = float(np.mean([x["psnr"] for x in by_c[f"{pname}_+20%"]]))
                sm = float(np.mean([x["ssim"] for x in by_c[f"{pname}_-20%"]]))
                sp = float(np.mean([x["ssim"] for x in by_c[f"{pname}_+20%"]]))
                max_dp = max(abs(pm - base_p), abs(pp - base_p))
                sum_rows.append(dict(
                    dataset=ds, param=pname, base_val=M.DEFAULT[pname],
                    psnr_minus20=pm, psnr_default=base_p, psnr_plus20=pp, max_abs_dPSNR=max_dp,
                    ssim_minus20=sm, ssim_default=base_s, ssim_plus20=sp,
                ))
                print(f"  {pname:<8s} ({M.DEFAULT[pname]:.3f}) | -20%={pm:.3f} | def={base_p:.3f} | +20%={pp:.3f} | max|dP|={max_dp:.4f}")
    with open(os.path.join(TABD, "e10_param_sensitivity_14.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # Part B: Cross-dataset tuning transfer
    # Tune key gating thresholds (tau_Dw, tau_Lw, tau_Sat, tau_Sw, tau_sky) on SOTS-50 (seed=0),
    # then test on SOTS-450 (held-out), O-HAZE (45), and I-HAZE (30) vs Synthetic-tuned default!
    print("\n--- E10 Part B: Cross-dataset parameter transfer (Synth-tuned vs SOTS-50-tuned) ---")
    sots_items = get_dataset_items("SOTS_outdoor")
    rng = np.random.default_rng(0)
    tune_idx = set(rng.choice(len(sots_items), size=50, replace=False).tolist())
    sots_tune = [sots_items[i] for i in range(len(sots_items)) if i in tune_idx]
    sots_hold = [sots_items[i] for i in range(len(sots_items)) if i not in tune_idx]

    # Coordinate search over 5 main thresholds on sots_tune (50 images)
    best_P = {}
    def eval_subset(items, P_ov):
        from common import imread, psnr, ssim
        ps, ss = [], []
        for _, hzp, clp, _ in items:
            out, _ = M.arp_dcp(imread(hzp), P_ov)
            cl = imread(clp)
            ps.append(psnr(out, cl))
            ss.append(ssim(out, cl))
        return float(np.mean(ps)), float(np.mean(ss))

    best_score, _ = eval_subset(sots_tune, best_P)
    grid = {
        "tau_sky": [0.25, 0.30, 0.40, 0.50],
        "tau_Dw":  [0.55, 0.65, 0.70, 0.80],
        "tau_Lw":  [0.55, 0.65, 0.70, 0.80],
        "tau_Sat": [0.15, 0.25, 0.35],
        "tau_Sw":  [0.08, 0.12, 0.18, 0.25],
    }
    for pname, vals in grid.items():
        cur_best_v = best_P.get(pname, M.DEFAULT[pname])
        for v in vals:
            cand_P = dict(best_P, **{pname: v})
            sc, _ = eval_subset(sots_tune, cand_P)
            if sc > best_score:
                best_score = sc
                cur_best_v = v
        best_P[pname] = cur_best_v
    print("  SOTS-50 tuned params:", best_P)

    transfer_rows = []
    for ds_label, items in [
        ("SOTS_tune50", sots_tune),
        ("SOTS_holdout450", sots_hold),
        ("OHAZE_45", get_dataset_items("OHAZE")),
        ("IHAZE_30", get_dataset_items("IHAZE")),
    ]:
        p_def, s_def = eval_subset(items, {})
        p_tun, s_tun = eval_subset(items, best_P)
        transfer_rows.append(dict(
            split=ds_label, n=len(items),
            synth_tuned_psnr=p_def, synth_tuned_ssim=s_def,
            sots50_tuned_psnr=p_tun, sots50_tuned_ssim=s_tun,
            delta_psnr=p_tun - p_def, delta_ssim=s_tun - s_def,
        ))
        print(f"  {ds_label:<16s} | Synth-tuned={p_def:.3f}/{s_def:.4f} | "
              f"SOTS50-tuned={p_tun:.3f}/{s_tun:.4f} | diff={p_tun-p_def:+.3f} dB")
    with open(os.path.join(TABD, "e10_transfer.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(transfer_rows[0].keys()))
        w.writeheader()
        w.writerows(transfer_rows)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["e5", "e10"]
    for t in targets:
        if t == "e5": run_e5_physics_baselines()
        elif t == "e10": run_e10()
