# -*- coding: utf-8 -*-
"""Fast parallelized P0 experiments: E1, E2, E3, E4 (deduplicated + per-image logs).

- E1: Linear-space baseline comparison across ALL 7 splits (Synth Homog/NonHomog + 5 public)
      with strictly matched parameters (omega=0.95, r=7, gf_r=16, eps=1e-3, t0=0.1, fast_guided_filter).
- E2: Linearization / de-gamma test (gamma=1.0, gamma=2.2, piecewise IEC sRGB) for both DCP+FGF and ARP-DCP
      on SOTS-outdoor, O-HAZE, I-HAZE.
- E3: Removing S and replacing S with D_n-based proxies (1 - D_n and 1 - D(I)/A_min) in Eqs.(7)-(8)
      on Synth-Homog, Synth-NonHomog, SOTS-outdoor, O-HAZE, I-HAZE.
- E4: Full-dataset ablation (Full / w/o alpha_w / w/o alpha_s / w/o robust A* / w/o S / Lin_DCP+FGF)
      across ALL 7 splits.
"""
import os
import sys
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABD = os.path.join(ROOT, "results", "tables")
PUB = os.path.join(ROOT, "data", "public")


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def srgb_to_lin_piecewise(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def lin_to_srgb_piecewise(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055).astype(np.float32)


def to_lin_mode(x, mode="g22"):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    if mode == "g10":
        return x
    elif mode == "g22":
        return np.power(x, 2.2).astype(np.float32)
    elif mode == "srgb":
        return srgb_to_lin_piecewise(x)
    raise ValueError(mode)


def to_srgb_mode(x, mode="g22"):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    if mode == "g10":
        return x
    elif mode == "g22":
        return np.power(x, 1.0 / 2.2).astype(np.float32)
    elif mode == "srgb":
        return lin_to_srgb_piecewise(x)
    raise ValueError(mode)


def run_variant_on_img(hz, variant_spec):
    from common import (dark_channel, fast_guided_filter, luminance, saturation,
                        gradient_mag, sigmoid, estimate_A_dcp)
    import arp_dcp as M

    kind = variant_spec["kind"]
    if kind == "dcp_fgf":
        lm = variant_spec["lin_mode"]
        sfm = variant_spec.get("sky_floor_mode", None)
        omega, r, gf_r, eps, t0 = 0.95, 7, 16, 1e-3, 0.1
        I = to_lin_mode(hz, lm)
        A = np.clip(estimate_A_dcp(I, r), 0.05, 1.0)
        Dn = dark_channel(I / A[None, None, :], r)
        t = 1.0 - omega * Dn
        guide = luminance(I)
        if sfm == "global_030":
            t = np.maximum(t, 0.30)
        elif sfm == "dn_sky_030":
            LA = float(luminance(A[None, None, :])[0, 0])
            Ln = np.clip(guide / max(LA, 1e-3), 0, 1.6)
            G = gradient_mag(I)
            cs = (sigmoid((Dn - 0.85) / 0.04)
                  * sigmoid((Ln - 0.80) / 0.08)
                  * sigmoid((0.06 - G) / 0.02))
            a_s = np.clip(fast_guided_filter(guide, cs, gf_r, eps), 0, 1)
            t = (1.0 - a_s) * t + a_s * np.maximum(t, 0.30)
        t = np.clip(t, 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(guide, t, gf_r, eps), 0.0, 1.0)
        J = (I - A[None, None, :]) / np.maximum(t_ref, t0)[..., None] + A[None, None, :]
        return to_srgb_mode(np.clip(J, 0, 1), lm)

    elif kind == "arp":
        p = M.DEFAULT
        lm = variant_spec["lin_mode"]
        s_mode = variant_spec["s_mode"]
        use_robust_A = variant_spec["use_robust_A"]
        use_alpha_w = variant_spec["use_alpha_w"]
        use_alpha_s = variant_spec["use_alpha_s"]

        Ilin = to_lin_mode(hz, lm)
        if use_robust_A:
            A, _ = M.estimate_A_robust(Ilin, p["r"], tp=p["tp_est"], lam=p["lam_d"],
                                       qL=p["cand_L"], qG=p["cand_G"], iters=p["a_iters"])
        else:
            A = np.clip(estimate_A_dcp(Ilin, p["r"]), 0.05, 1.0)

        Dn = dark_channel(Ilin / A[None, None, :], p["r"])
        LA = float(luminance(A[None, None, :])[0, 0])
        Ln = np.clip(luminance(Ilin) / max(LA, 1e-3), 0, 1.6)
        Sat = saturation(Ilin)
        G = gradient_mag(Ilin)

        base_s = (sigmoid((Dn - p["tau_D"]) / p["s_D"])
                  * sigmoid((Ln - p["tau_L"]) / p["s_L"])
                  * sigmoid((p["tau_G"] - G) / p["s_G"]))
        base_w = (sigmoid((Dn - p["tau_Dw"]) / p["s_Dw"])
                  * sigmoid((Ln - p["tau_Lw"]) / p["s_Lw"])
                  * sigmoid((p["tau_Sat"] - Sat) / p["s_Sat"]))

        if s_mode == "pert":
            resp = M.perturbation_response(Ilin, A, p["r"], p["tp_list"],
                                           eta=p["eta"], sw_thr=p["sw_thr"])
            Sbar = resp["Sbar"]
            c_s = base_s * np.exp(-(Sbar / p["tau_S"]) ** 2)
            c_w = base_w * (1.0 - np.exp(-(Sbar / p["tau_Sw"]) ** 2))
        elif s_mode == "none":
            c_s = base_s
            c_w = base_w
        elif s_mode == "one_m_Dn":
            Sproxy = 1.0 - Dn
            c_s = base_s * np.exp(-(Sproxy / p["tau_S"]) ** 2)
            c_w = base_w * (1.0 - np.exp(-(Sproxy / p["tau_Sw"]) ** 2))
        elif s_mode == "one_m_DAmin":
            D0 = dark_channel(Ilin, p["r"])
            minA = max(float(np.min(A)), 1e-3)
            Sproxy = 1.0 - D0 / minA
            c_s = base_s * np.exp(-(Sproxy / p["tau_S"]) ** 2)
            c_w = base_w * (1.0 - np.exp(-(Sproxy / p["tau_Sw"]) ** 2))
        else:
            raise ValueError(s_mode)

        guide = luminance(Ilin)
        a_s = np.clip(fast_guided_filter(guide, c_s, p["gf_r"], p["eps"]), 0, 1)
        a_w = np.clip(fast_guided_filter(guide, c_w, p["gf_r"], p["eps"]), 0, 1) * (1.0 - a_s)
        if not use_alpha_s:
            a_s = np.zeros_like(a_s)
        if not use_alpha_w:
            a_w = np.zeros_like(a_w)

        t_w = 1.0 - p["omega"] * (1.0 - a_w) * Dn
        t = (1.0 - a_s) * t_w + a_s * np.maximum(t_w, p["tau_sky"])
        t = np.clip(t, 0.01, 1.0)
        t_ref = np.clip(fast_guided_filter(guide, t, p["gf_r"], p["eps"]), 0.0, 1.0)
        J = (Ilin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
        return to_srgb_mode(np.clip(J, 0, 1), lm)
    raise ValueError(kind)


def _eval_one_image_all_variants(args):
    ds_name, img_name, hz_path, cl_path, mask_paths, variant_list = args
    from common import imread, psnr, ssim, ciede2000, masked_psnr, masked_ssim

    hz = imread(hz_path)
    cl = imread(cl_path)
    masks = None
    if mask_paths is not None:
        masks = {k: imread(p)[..., 0] > 0.5 for k, p in mask_paths.items()}

    rows = []
    for vname, spec in variant_list:
        out = run_variant_on_img(hz, spec)
        row = dict(
            dataset=ds_name, image=img_name, variant=vname,
            psnr=psnr(out, cl), ssim=ssim(out, cl), de2000=ciede2000(out, cl)
        )
        if masks is not None:
            row["psnr_sky"] = masked_psnr(out, cl, masks["sky"])
            row["ssim_sky"] = masked_ssim(out, cl, masks["sky"])
            row["psnr_white"] = masked_psnr(out, cl, masks["white"])
            row["psnr_light"] = masked_psnr(out, cl, masks["light"])
        rows.append(row)
    return rows


def get_dataset_items(ds_name):
    if ds_name in ("Synth_Homog", "Synth_NonHomog"):
        split = "test" if ds_name == "Synth_Homog" else "test_nonuniform"
        d = os.path.join(ROOT, "data", split)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        items = []
        for m in meta:
            nm = m["name"]
            mpaths = {k: os.path.join(d, "masks", k, nm + ".png") for k in ("sky", "white", "light")}
            items.append((nm, os.path.join(d, "hazy", nm + ".png"),
                          os.path.join(d, "clean", nm + ".png"), mpaths))
        return items
    else:
        d = os.path.join(PUB, ds_name)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        return [(m["name"], os.path.join(d, "hazy", m["name"] + ".png"),
                 os.path.join(d, "clean", m["name"] + ".png"), None) for m in meta]


# Master dictionary of all unique variants across E1, E2, E3, E4
VARIANTS = {
    "sRGB_DCP+FGF":                dict(kind="dcp_fgf", lin_mode="g10"),
    "Lin_DCP+FGF":                 dict(kind="dcp_fgf", lin_mode="g22"),
    "sRGBpw_DCP+FGF":              dict(kind="dcp_fgf", lin_mode="srgb"),
    "Lin_DCP+FGF+GlobalFloor0.3":  dict(kind="dcp_fgf", lin_mode="g22", sky_floor_mode="global_030"),
    "Lin_DCP+FGF+SkyFloor0.3":     dict(kind="dcp_fgf", lin_mode="g22", sky_floor_mode="dn_sky_030"),
    "ARP_Full":                    dict(kind="arp", lin_mode="g22",  s_mode="pert",       use_robust_A=True,  use_alpha_w=True,  use_alpha_s=True),
    "ARP_Fast_woA*":               dict(kind="arp", lin_mode="g22",  s_mode="pert",       use_robust_A=False, use_alpha_w=True,  use_alpha_s=True),
    "ARP_wo_alpha_w":              dict(kind="arp", lin_mode="g22",  s_mode="pert",       use_robust_A=True,  use_alpha_w=False, use_alpha_s=True),
    "ARP_wo_alpha_s":              dict(kind="arp", lin_mode="g22",  s_mode="pert",       use_robust_A=True,  use_alpha_w=True,  use_alpha_s=False),
    "ARP_wo_S":                    dict(kind="arp", lin_mode="g22",  s_mode="none",       use_robust_A=True,  use_alpha_w=True,  use_alpha_s=True),
    "ARP_S_1mDn":                  dict(kind="arp", lin_mode="g22",  s_mode="one_m_Dn",   use_robust_A=True,  use_alpha_w=True,  use_alpha_s=True),
    "ARP_S_1mDAmin":               dict(kind="arp", lin_mode="g22",  s_mode="one_m_DAmin",use_robust_A=True,  use_alpha_w=True,  use_alpha_s=True),
    "ARP_g10":                     dict(kind="arp", lin_mode="g10",  s_mode="pert",       use_robust_A=True,  use_alpha_w=True,  use_alpha_s=True),
    "ARP_srgbpw":                  dict(kind="arp", lin_mode="srgb", s_mode="pert",       use_robust_A=True,  use_alpha_w=True,  use_alpha_s=True),
}

# Which variants to evaluate on each dataset
DS_VARIANTS = {
    "Synth_Homog":    ["sRGB_DCP+FGF", "Lin_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3", "Lin_DCP+FGF+SkyFloor0.3",
                       "ARP_Full", "ARP_Fast_woA*", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_wo_S", "ARP_S_1mDn", "ARP_S_1mDAmin"],
    "Synth_NonHomog": ["sRGB_DCP+FGF", "Lin_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3", "Lin_DCP+FGF+SkyFloor0.3",
                       "ARP_Full", "ARP_Fast_woA*", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_wo_S", "ARP_S_1mDn", "ARP_S_1mDAmin"],
    "SOTS_outdoor":   ["sRGB_DCP+FGF", "Lin_DCP+FGF", "sRGBpw_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3", "Lin_DCP+FGF+SkyFloor0.3",
                       "ARP_Full", "ARP_Fast_woA*", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_wo_S", "ARP_S_1mDn", "ARP_S_1mDAmin",
                       "ARP_g10", "ARP_srgbpw"],
    "OHAZE":          ["sRGB_DCP+FGF", "Lin_DCP+FGF", "sRGBpw_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3", "Lin_DCP+FGF+SkyFloor0.3",
                       "ARP_Full", "ARP_Fast_woA*", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_wo_S", "ARP_S_1mDn", "ARP_S_1mDAmin",
                       "ARP_g10", "ARP_srgbpw"],
    "IHAZE":          ["sRGB_DCP+FGF", "Lin_DCP+FGF", "sRGBpw_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3", "Lin_DCP+FGF+SkyFloor0.3",
                       "ARP_Full", "ARP_Fast_woA*", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_wo_S", "ARP_S_1mDn", "ARP_S_1mDAmin",
                       "ARP_g10", "ARP_srgbpw"],
    "NHHAZE":         ["sRGB_DCP+FGF", "Lin_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3", "Lin_DCP+FGF+SkyFloor0.3",
                       "ARP_Full", "ARP_Fast_woA*", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_wo_S"],
    "DenseHaze":      ["sRGB_DCP+FGF", "Lin_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3", "Lin_DCP+FGF+SkyFloor0.3",
                       "ARP_Full", "ARP_Fast_woA*", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_wo_S"],
}


def aggregate(rows):
    by_dv = {}
    for r in rows:
        by_dv.setdefault((r["dataset"], r["variant"]), []).append(r)
    agg = {}
    for (ds, v), rs in by_dv.items():
        d = dict(
            dataset=ds, variant=v, n=len(rs),
            psnr=float(np.mean([x["psnr"] for x in rs])),
            psnr_sd=float(np.std([x["psnr"] for x in rs], ddof=1)),
            ssim=float(np.mean([x["ssim"] for x in rs])),
            ssim_sd=float(np.std([x["ssim"] for x in rs], ddof=1)),
            de2000=float(np.mean([x["de2000"] for x in rs])),
            de2000_sd=float(np.std([x["de2000"] for x in rs], ddof=1)),
        )
        if "psnr_sky" in rs[0]:
            d["psnr_sky"] = float(np.nanmean([x["psnr_sky"] for x in rs]))
            d["ssim_sky"] = float(np.nanmean([x["ssim_sky"] for x in rs]))
            d["psnr_white"] = float(np.nanmean([x["psnr_white"] for x in rs]))
            d["psnr_light"] = float(np.nanmean([x["psnr_light"] for x in rs]))
        agg[(ds, v)] = d
    return agg


def save_csv(path, rows, keys):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.perf_counter()
    n_workers = min(14, max(1, (os.cpu_count() or 4) - 2))
    print(f"Running deduplicated P0 E1-E4 with {n_workers} worker processes...")

    all_per_image = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for ds_name, vnames in DS_VARIANTS.items():
            ts = time.perf_counter()
            items = get_dataset_items(ds_name)
            vlist = [(vn, VARIANTS[vn]) for vn in vnames]
            tasks = [(ds_name, nm, hzp, clp, mp, vlist) for (nm, hzp, clp, mp) in items]
            ds_rows = []
            for res_rows in ex.map(_eval_one_image_all_variants, tasks, chunksize=4):
                ds_rows.extend(res_rows)
            all_per_image.extend(ds_rows)
            print(f"  Finished {ds_name:15s} (N={len(items):3d}, {len(vnames):2d} variants) in {time.perf_counter()-ts:.1f}s")

    # Save per-image table
    per_img_keys = ["dataset", "image", "variant", "psnr", "ssim", "de2000",
                    "psnr_sky", "ssim_sky", "psnr_white", "psnr_light"]
    save_csv(os.path.join(TABD, "p0_e1_e4_per_image.csv"), all_per_image, per_img_keys)

    agg = aggregate(all_per_image)
    sum_keys = ["dataset", "n", "variant", "psnr", "psnr_sd", "ssim", "ssim_sd",
                "de2000", "de2000_sd", "psnr_sky", "ssim_sky", "psnr_white", "psnr_light"]

    # E1
    print("\n================ E1: LINEAR-SPACE BASELINE ================")
    e1_v = ["sRGB_DCP+FGF", "Lin_DCP+FGF", "Lin_DCP+FGF+GlobalFloor0.3",
            "Lin_DCP+FGF+SkyFloor0.3", "ARP_Fast_woA*", "ARP_Full"]
    e1_rows = []
    for ds in DS_VARIANTS:
        print(f"\n--- E1 {ds} ---")
        for v in e1_v:
            r = agg[(ds, v)]
            e1_rows.append(r)
            ex_s = f" | SkySSIM={r['ssim_sky']:.4f} | White={r['psnr_white']:.2f} | Light={r['psnr_light']:.2f}" if "psnr_white" in r else ""
            print(f"  {v:<28s} | PSNR={r['psnr']:.3f} | SSIM={r['ssim']:.4f} | dE={r['de2000']:.3f}{ex_s}")
    save_csv(os.path.join(TABD, "e1_linear_baseline.csv"), e1_rows, sum_keys)

    # E2
    print("\n================ E2: LINEARIZATION CHECK ================")
    e2_rows = []
    e2_map = [
        ("DCP+FGF", "g10",  "sRGB_DCP+FGF"),
        ("DCP+FGF", "g22",  "Lin_DCP+FGF"),
        ("DCP+FGF", "srgb", "sRGBpw_DCP+FGF"),
        ("ARP-DCP", "g10",  "ARP_g10"),
        ("ARP-DCP", "g22",  "ARP_Full"),
        ("ARP-DCP", "srgb", "ARP_srgbpw"),
    ]
    for ds in ("SOTS_outdoor", "OHAZE", "IHAZE"):
        print(f"\n--- E2 {ds} ---")
        for mtag, curve, v in e2_map:
            r = agg[(ds, v)]
            row = dict(dataset=ds, method=mtag, curve=curve, psnr=r["psnr"], ssim=r["ssim"], de2000=r["de2000"])
            e2_rows.append(row)
            print(f"  {mtag:<8s} {curve:<5s} | PSNR={r['psnr']:.3f} | SSIM={r['ssim']:.4f} | dE={r['de2000']:.3f}")
    save_csv(os.path.join(TABD, "e2_linearization.csv"), e2_rows, ["dataset", "method", "curve", "psnr", "ssim", "de2000"])

    # E3
    print("\n================ E3: S-TERM ABLATION & Dn REPLACEMENT ================")
    e3_v = ["ARP_Full", "ARP_wo_S", "ARP_S_1mDn", "ARP_S_1mDAmin"]
    e3_rows = []
    for ds in ("Synth_Homog", "Synth_NonHomog", "SOTS_outdoor", "OHAZE", "IHAZE"):
        print(f"\n--- E3 {ds} ---")
        for v in e3_v:
            r = agg[(ds, v)]
            e3_rows.append(r)
            ex_s = f" | SkySSIM={r['ssim_sky']:.4f} | White={r['psnr_white']:.2f}" if "psnr_white" in r else ""
            print(f"  {v:<16s} | PSNR={r['psnr']:.3f} | SSIM={r['ssim']:.4f} | dE={r['de2000']:.3f}{ex_s}")
    save_csv(os.path.join(TABD, "e3_s_ablation.csv"), e3_rows, sum_keys)

    # E4
    print("\n================ E4: FULL-DATASET ABLATION ================")
    e4_v = ["ARP_Full", "ARP_wo_alpha_w", "ARP_wo_alpha_s", "ARP_Fast_woA*", "ARP_wo_S", "Lin_DCP+FGF"]
    e4_rows = []
    for ds in DS_VARIANTS:
        print(f"\n--- E4 {ds} ---")
        for v in e4_v:
            r = agg[(ds, v)]
            e4_rows.append(r)
            ex_s = f" | SkySSIM={r['ssim_sky']:.4f} | White={r['psnr_white']:.2f}" if "psnr_white" in r else ""
            print(f"  {v:<16s} | PSNR={r['psnr']:.3f} | SSIM={r['ssim']:.4f} | dE={r['de2000']:.3f}{ex_s}")
    save_csv(os.path.join(TABD, "e4_full_ablation.csv"), e4_rows, sum_keys)

    print(f"\nALL E1-E4 DONE in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
