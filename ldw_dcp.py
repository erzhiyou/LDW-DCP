# -*- coding: utf-8 -*-
"""LDW-DCP: Linear-Space Dual-Weight Dark Channel Prior for Single-Image Dehazing.

Reference implementation for:
  Haoxiang Fu, "Single-image dehazing via linear-space dual-weight transmission
  correction and failure analysis of the dark channel prior,"
  Journal of Electronic Imaging (SPIE), 2026.

Usage (CLI):
  python ldw_dcp.py --input hazy.png --output dehazed.png
  python ldw_dcp.py --input hazy.png --output dehazed.png --curve srgb --save-maps maps_dir
"""
import argparse
import os
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


# Global default hyperparameters (hand-tuned once on 80-pair synthetic val split,
# then fixed across all public benchmarks; see Section 4.1 of the paper).
DEFAULT_PARAMS: Dict[str, float] = {
    "gamma": 2.2,
    "omega": 0.95,
    "r": 7,            # Dark channel patch radius (15x15 window)
    "t0": 0.1,         # Minimum transmission guard in reconstruction
    "gf_r": 16,        # Fast guided filter radius
    "gf_s": 4,         # Fast guided filter subsampling factor
    "eps": 1e-3,       # Fast guided filter regularization
    "tau_sky": 0.30,   # Sky transmission floor
    # Sky gating parameters (6)
    "tau_D": 0.85,
    "s_D": 0.04,
    "tau_L": 0.80,
    "s_L": 0.08,
    "tau_G": 0.06,
    "s_G": 0.02,
    # Bright-object gating parameters (6)
    "tau_Dw": 0.70,
    "s_Dw": 0.05,
    "tau_Lw": 0.70,
    "s_Lw": 0.10,
    "tau_Sat": 0.25,
    "s_Sat": 0.05,
}


def to_linear(img: np.ndarray, curve: str = "g22", gamma: float = 2.2) -> np.ndarray:
    """Map display sRGB image in [0, 1] to linear radiance space."""
    x = np.clip(img.astype(np.float32), 0.0, 1.0)
    if curve == "g10":
        return x
    if curve == "g22":
        return np.power(x, gamma, dtype=np.float32)
    if curve == "srgb":
        return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)
    raise ValueError(f"Unsupported linearization curve: {curve!r} (expected 'g22', 'srgb', or 'g10')")


def to_srgb(img: np.ndarray, curve: str = "g22", gamma: float = 2.2) -> np.ndarray:
    """Map linear radiance image in [0, 1] back to display sRGB."""
    x = np.clip(img.astype(np.float32), 0.0, 1.0)
    if curve == "g10":
        return x
    if curve == "g22":
        return np.power(x, 1.0 / gamma, dtype=np.float32)
    if curve == "srgb":
        return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)
    raise ValueError(f"Unsupported linearization curve: {curve!r}")


def luminance(img: np.ndarray) -> np.ndarray:
    """BT.601 luminance in linear space."""
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def saturation(img: np.ndarray) -> np.ndarray:
    """Linear-space HSV-style color saturation."""
    mx = img.max(axis=2)
    mn = img.min(axis=2)
    return (mx - mn) / (mx + 1e-6)


def gradient_mag(img: np.ndarray) -> np.ndarray:
    """3x3 Sobel gradient magnitude of luminance."""
    g = luminance(img).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def dark_channel(img: np.ndarray, r: int = 7) -> np.ndarray:
    """O(N) morphological dark channel with patch radius r ((2r+1)x(2r+1))."""
    minc = img.min(axis=2).astype(np.float32)
    k = 2 * int(r) + 1
    return cv2.erode(minc, np.ones((k, k), np.uint8))


def estimate_airlight_dcp(img: np.ndarray, r: int = 7, top: float = 0.001) -> np.ndarray:
    """Estimate global atmospheric light as mean RGB of top-0.1% dark-channel pixels."""
    dark = dark_channel(img, r)
    flat = dark.ravel()
    n = max(int(top * flat.size), 1)
    idx = np.argpartition(flat, -n)[-n:]
    return img.reshape(-1, 3)[idx].mean(axis=0).astype(np.float32)


def fast_guided_filter(
    guide: np.ndarray, p: np.ndarray, r: int = 16, eps: float = 1e-3, s: int = 4
) -> np.ndarray:
    """Fast guided filter (He & Sun, 2015) with spatial subsampling factor s."""
    h, w = guide.shape
    hs, ws = max(h // s, 8), max(w // s, 8)
    I_s = cv2.resize(guide.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    p_s = cv2.resize(p.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    rs = max(int(r) // s, 1)
    k = (2 * rs + 1, 2 * rs + 1)
    mean_I = cv2.boxFilter(I_s, -1, k)
    mean_p = cv2.boxFilter(p_s, -1, k)
    corr_I = cv2.boxFilter(I_s * I_s, -1, k)
    corr_Ip = cv2.boxFilter(I_s * p_s, -1, k)
    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.resize(cv2.boxFilter(a, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)
    mean_b = cv2.resize(cv2.boxFilter(b, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)
    return mean_a * guide + mean_b


def ldw_dcp(
    img_srgb: np.ndarray,
    curve: str = "g22",
    params: Optional[Dict[str, float]] = None,
    use_alpha_s: bool = True,
    use_alpha_w: bool = True,
    return_aux: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Run LDW-DCP dehazing on an RGB float32 image in [0, 1].

    Args:
        img_srgb: HxWx3 float32 RGB image in [0, 1].
        curve: Linearization curve ('g22' default, 'srgb' piecewise IEC, or 'g10').
        params: Optional override dictionary of hyperparameters.
        use_alpha_s: Enable soft sky transmission floor weight alpha_s.
        use_alpha_w: Enable soft bright-object protection weight alpha_w.
        return_aux: If True, populate auxiliary maps (A, t_ref, alpha_s, alpha_w, timing).

    Returns:
        (restored_srgb, aux_dict)
    """
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    t_start = time.perf_counter()

    # 1. Power-law (or IEC sRGB) linearization & global airlight A
    I_lin = to_linear(img_srgb, curve=curve, gamma=p["gamma"])
    r = int(p["r"])
    A = np.clip(estimate_airlight_dcp(I_lin, r=r), 0.05, 1.0)

    # 2. Four normalized linear-space cues (Eqs. 4-7)
    D_n = dark_channel(I_lin / A[None, None, :], r=r)
    L = luminance(I_lin)
    L_A = float(luminance(A[None, None, :])[0, 0])
    L_n = np.clip(L / max(L_A, 1e-3), 0.0, 1.6)
    G = gradient_mag(I_lin)
    Sat = saturation(I_lin)

    # 3. Softly exclusive fast-guided dual weights (Eqs. 8-10)
    gf_r, gf_s, eps = int(p["gf_r"]), int(p["gf_s"]), float(p["eps"])
    if use_alpha_s:
        c_s = (
            sigmoid((D_n - p["tau_D"]) / p["s_D"])
            * sigmoid((L_n - p["tau_L"]) / p["s_L"])
            * sigmoid((p["tau_G"] - G) / p["s_G"])
        )
        alpha_s = np.clip(fast_guided_filter(L, c_s, gf_r, eps, gf_s), 0.0, 1.0)
    else:
        alpha_s = np.zeros_like(D_n)

    if use_alpha_w:
        c_w = (
            sigmoid((D_n - p["tau_Dw"]) / p["s_Dw"])
            * sigmoid((L_n - p["tau_Lw"]) / p["s_Lw"])
            * sigmoid((p["tau_Sat"] - Sat) / p["s_Sat"])
        )
        alpha_w = np.clip(fast_guided_filter(L, c_w, gf_r, eps, gf_s), 0.0, 1.0) * (1.0 - alpha_s)
    else:
        alpha_w = np.zeros_like(D_n)

    # 4. Dual-weight transmission, guided refinement, and ASM inversion (Eqs. 11-13)
    t_w = 1.0 - p["omega"] * (1.0 - alpha_w) * D_n
    t_coarse = np.clip((1.0 - alpha_s) * t_w + alpha_s * np.maximum(t_w, p["tau_sky"]), 0.01, 1.0)
    t_ref = np.clip(fast_guided_filter(L, t_coarse, gf_r, eps, gf_s), 0.0, 1.0)

    J_lin = (I_lin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
    J_srgb = to_srgb(np.clip(J_lin, 0.0, 1.0), curve=curve, gamma=p["gamma"])

    aux: Dict[str, np.ndarray] = {}
    if return_aux:
        aux = {
            "A": A,
            "t_ref": t_ref,
            "alpha_s": alpha_s,
            "alpha_w": alpha_w,
            "elapsed_s": np.array(time.perf_counter() - t_start, dtype=np.float64),
        }
    return J_srgb, aux


def imread_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def imwrite_rgb(path: str, img: np.ndarray) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    u8 = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description="LDW-DCP Single-Image Dehazing CLI")
    parser.add_argument("-i", "--input", required=True, help="Path to hazy input image")
    parser.add_argument("-o", "--output", required=True, help="Path to save dehazed RGB image")
    parser.add_argument(
        "--curve",
        choices=["g22", "srgb", "g10"],
        default="g22",
        help="Linearization curve (default: g22)",
    )
    parser.add_argument("--omega", type=float, default=DEFAULT_PARAMS["omega"], help="Haze retention omega (default: 0.95)")
    parser.add_argument("--tau-sky", type=float, default=DEFAULT_PARAMS["tau_sky"], help="Sky floor tau_sky (default: 0.30)")
    parser.add_argument("--save-maps", default=None, help="Optional directory to save alpha_s, alpha_w, and t_ref maps")
    args = parser.parse_args()

    img = imread_rgb(args.input)
    out, aux = ldw_dcp(
        img,
        curve=args.curve,
        params={"omega": args.omega, "tau_sky": args.tau_sky},
        return_aux=True,
    )
    imwrite_rgb(args.output, out)
    print(
        f"Dehazed {args.input} -> {args.output} "
        f"({img.shape[1]}x{img.shape[0]}, curve={args.curve}, "
        f"A={np.round(aux['A'], 3).tolist()}, time={float(aux['elapsed_s'])*1000:.1f} ms)"
    )

    if args.save_maps:
        os.makedirs(args.save_maps, exist_ok=True)
        for name in ("alpha_s", "alpha_w", "t_ref"):
            gray = (np.clip(aux[name], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            cv2.imwrite(os.path.join(args.save_maps, f"{name}.png"), gray)


if __name__ == "__main__":
    main()
