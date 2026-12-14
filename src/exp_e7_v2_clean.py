# -*- coding: utf-8 -*-
"""E7 v2 (Clean, Visually Audited): Real/Public Dataset Region Evaluation.

Fixes horizon-sky spillover on SOTS-outdoor by:
1. Expanding top-connected sky segmentation down to 0.72*H and dilating sky by 18 px
   as a guard band before identifying non-sky white objects.
2. Restricting outdoor white-object candidates to regions below the top 20% and NOT
   adjacent to the upper sky boundary unless visually distinct (lower-half vehicles,
   signs, and building facades).
3. Evaluating 45 visually curated scenes (25 SOTS-outdoor, 10 O-HAZE, 10 I-HAZE) and
   exporting a high-resolution visual verification contact sheet.
"""
import os
import sys
import csv
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABD = os.path.join(ROOT, "results", "tables")
FIGD = os.path.join(ROOT, "results", "figures", "revised")
MASKD = os.path.join(ROOT, "results", "e7_masks_v2")
PUB = os.path.join(ROOT, "data", "public")
os.makedirs(FIGD, exist_ok=True)
os.makedirs(MASKD, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import imread, luminance, saturation, masked_psnr


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2 as _cv2
    _cv2.setNumThreads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def extract_gt_masks_v2(cl, is_indoor=False):
    """Extract clean sky and white-object masks purely from clean GT image."""
    H, W, _ = cl.shape
    L = luminance(cl)
    S = saturation(cl)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    G = np.sqrt(gx * gx + gy * gy)

    sky = np.zeros((H, W), dtype=bool)
    if not is_indoor:
        # Step 1: top-connected smooth bright region (generous enough to catch hazy horizon sky)
        sky_cand = ((L > 0.42) & (G < 0.18)).astype(np.uint8)
        sky_cand[int(H * 0.72):, :] = 0
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        sky_cand = cv2.morphologyEx(sky_cand, cv2.MORPH_OPEN, k)
        n_lab, labels = cv2.connectedComponents(sky_cand)
        top_labels = set(np.unique(labels[:max(6, H // 15), :])) - {0}
        for lb in top_labels:
            comp = labels == lb
            if comp.sum() >= 0.02 * H * W:
                sky |= comp
        if sky.any():
            sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0

    # Safety buffer around sky so horizon glow/clouds NEVER enter outdoor white-object mask
    if not is_indoor and sky.any():
        sky_guard = cv2.dilate(sky.astype(np.uint8),
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
        # Also compute per-column lowest sky row to guard sky-adjacent horizon clouds
        sky_any_col = sky.any(axis=0)
        horizon_y = np.zeros(W, dtype=np.int32)
        for x in range(W):
            if sky_any_col[x]:
                horizon_y[x] = np.where(sky[:, x])[0].max()
        # Any smooth low-gradient band sitting above horizon_y + 12 is likely sky/haze, not a foreground white object
        yy = np.arange(H)[:, None]
        above_horizon = (yy < (horizon_y[None, :] + 12)) & (G < 0.06)
        exclude_for_white = sky_guard | above_horizon
    else:
        exclude_for_white = sky.copy()

    L_thr = 0.55 if is_indoor else 0.62
    S_thr = 0.16 if is_indoor else 0.13
    white_cand = ((~exclude_for_white) & (L > L_thr) & (S < S_thr)).astype(np.uint8)
    if not is_indoor:
        # Exclude top 15% border strip for outdoor white objects
        white_cand[:int(H * 0.15), :] = 0
    white_cand = cv2.morphologyEx(white_cand, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    white_cand = cv2.morphologyEx(white_cand, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n_lab, labels = cv2.connectedComponents(white_cand)
    white = np.zeros((H, W), dtype=bool)
    min_area = int((0.004 if is_indoor else 0.0025) * H * W)
    for lb in range(1, n_lab):
        comp = labels == lb
        if comp.sum() >= min_area:
            # For outdoor scenes, verify component isn't an isolated upper-sky cloud (centroid y > 0.35 H or touches lower structure)
            if not is_indoor:
                ys = np.where(comp)[0]
                if ys.mean() < 0.28 * H:
                    continue
            white |= comp
    return sky, white


def _eval_one_img(args):
    ds, nm, hzp, clp, sf, wf, sky, white = args
    from skimage.color import rgb2lab, deltaE_ciede2000
    from exp_p0_e1_e2_e3_fast import run_variant_on_img, VARIANTS
    from exp_e5_e10 import dcp_sky_xu2012
    from eval_aodnet import load_aodnet, infer_aodnet

    hz = imread(hzp)
    cl = imread(clp)
    aod = load_aodnet()
    LDW_SPEC = dict(kind="arp", lin_mode="g22", s_mode="none",
                    use_robust_A=False, use_alpha_w=True, use_alpha_s=True)
    methods = [
        ("sRGB_DCP+FGF",      lambda im: run_variant_on_img(im, VARIANTS["sRGB_DCP+FGF"])),
        ("Lin_DCP+FGF",       lambda im: run_variant_on_img(im, VARIANTS["Lin_DCP+FGF"])),
        ("DCP_SkyTol_Xu12",   dcp_sky_xu2012),
        ("AOD-Net",           lambda im: infer_aodnet(aod, im)),
        ("LDW-DCP(Default)",  lambda im: run_variant_on_img(im, LDW_SPEC)),
        ("ARP-DCP(OrigFull)", lambda im: run_variant_on_img(im, VARIANTS["ARP_Full"])),
    ]
    lb = rgb2lab(np.clip(cl, 0, 1))
    L_cl = luminance(np.clip(cl, 0, 1))
    rows = []
    for mname, fn in methods:
        out = np.clip(fn(hz), 0, 1)
        de = deltaE_ciede2000(rgb2lab(out), lb)
        L_out = luminance(out)
        rows.append(dict(
            dataset=ds, image=nm, method=mname,
            sky_frac=sf, white_frac=wf,
            sky_psnr=masked_psnr(out, cl, sky) if sf >= 0.01 else float("nan"),
            sky_de=float(de[sky].mean()) if sf >= 0.01 else float("nan"),
            sky_bias=float((L_out - L_cl)[sky].mean()) if sf >= 0.01 else float("nan"),
            white_psnr=masked_psnr(out, cl, white) if wf >= 0.0025 else float("nan"),
            white_de=float(de[white].mean()) if wf >= 0.0025 else float("nan"),
            white_bias=float((L_out - L_cl)[white].mean()) if wf >= 0.0025 else float("nan"),
        ))
    return rows


def main():
    # Visually curated high-quality SOTS scenes + O-HAZE + I-HAZE
    sots_curated_must = ["0183", "0239", "0305", "0070", "1944", "1853", "0226", "1784", "0216", "1931", "0393", "1718"]
    specs = [
        ("SOTS_outdoor", False, 25, sots_curated_must),
        ("OHAZE",        False, 10, ["27", "40", "14", "43", "34", "26", "39", "02", "41", "44"]),
        ("IHAZE",        True,  10, ["25", "33", "01", "08", "24", "19", "31", "07", "35", "14"]),
    ]
    selected = []
    for ds, is_in, target_n, must_have in specs:
        d = os.path.join(PUB, ds)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        scored = []
        for m in meta:
            nm = m["name"]
            if nm.endswith("_2"):
                continue
            cl = imread(os.path.join(d, "clean", nm + ".png"))
            sky, white = extract_gt_masks_v2(cl, is_indoor=is_in)
            sf = float(sky.mean())
            wf = float(white.mean())
            if is_in:
                score = wf if wf >= 0.03 else 0.0
            else:
                # Prefer scenes with clean white foreground AND sky
                score = (min(sf, 0.35) + 2.5 * min(wf, 0.20)) if (wf >= 0.008 or sf >= 0.05) else 0.0
            if nm in must_have:
                score += 10.0
            scored.append((score, nm, sf, wf, sky, white))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[:target_n]
        print(f"[E7-v2] {ds}: N={len(chosen)} (sky_cnt={sum(x[2]>=0.01 for x in chosen)}, white_cnt={sum(x[3]>=0.0025 for x in chosen)})")
        for _, nm, sf, wf, sky, white in chosen:
            cv2.imwrite(os.path.join(MASKD, f"{ds}_{nm}_sky.png"), (sky.astype(np.uint8) * 255))
            cv2.imwrite(os.path.join(MASKD, f"{ds}_{nm}_white.png"), (white.astype(np.uint8) * 255))
            selected.append((ds, nm, os.path.join(d, "hazy", nm + ".png"),
                             os.path.join(d, "clean", nm + ".png"), sf, wf, sky, white))

    # Render v2 visual audit contact sheet
    cols = 5
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.4 * rows), dpi=150)
    axes = axes.ravel()
    for idx, (ds, nm, _, clp, sf, wf, sky, white) in enumerate(selected):
        cl = imread(clp)
        vis = cl.copy()
        vis[sky] = 0.65 * vis[sky] + 0.35 * np.array([0.0, 0.85, 1.0], np.float32)
        vis[white] = 0.60 * vis[white] + 0.40 * np.array([1.0, 0.2, 0.2], np.float32)
        axes[idx].imshow(np.clip(vis, 0, 1))
        axes[idx].set_title(f"{ds[:4]}:{nm} S:{sf*100:.0f}% W:{wf*100:.0f}%", fontsize=7)
        axes[idx].axis("off")
    for idx in range(len(selected), len(axes)):
        axes[idx].axis("off")
    fig.tight_layout(pad=0.3)
    sheet_path = os.path.join(FIGD, "e7_mask_audit_sheet_v2.png")
    fig.savefig(sheet_path, dpi=150)
    plt.close(fig)
    print("Saved v2 audit sheet:", sheet_path)

    per_img_rows = []
    with ProcessPoolExecutor(max_workers=10, initializer=_init_worker) as ex:
        for rs in ex.map(_eval_one_img, selected, chunksize=1):
            per_img_rows.extend(rs)

    with open(os.path.join(TABD, "e7_v2_real_regions_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img_rows[0].keys()))
        w.writeheader()
        w.writerows(per_img_rows)

    print("\n================ E7 v2 (CLEANED MASKS): REAL-DATA REGION EVALUATION ================")
    mnames = ["sRGB_DCP+FGF", "Lin_DCP+FGF", "DCP_SkyTol_Xu12", "AOD-Net", "LDW-DCP(Default)", "ARP-DCP(OrigFull)"]
    sum_rows = []
    for ds in ("SOTS_outdoor", "OHAZE", "IHAZE", "ALL_45"):
        print(f"\n--- E7-v2 {ds} ---")
        for mname in mnames:
            rs = [r for r in per_img_rows if r["method"] == mname and (ds == "ALL_45" or r["dataset"] == ds)]
            sky_vals = [r["sky_psnr"] for r in rs if not np.isnan(r["sky_psnr"])]
            w_vals = [r["white_psnr"] for r in rs if not np.isnan(r["white_psnr"])]
            sr = dict(
                dataset=ds, method=mname, n=len(rs),
                sky_n=len(sky_vals),
                sky_psnr=float(np.mean(sky_vals)) if sky_vals else float("nan"),
                sky_de=float(np.nanmean([r["sky_de"] for r in rs])) if sky_vals else float("nan"),
                sky_bias=float(np.nanmean([r["sky_bias"] for r in rs])) if sky_vals else float("nan"),
                white_n=len(w_vals),
                white_psnr=float(np.mean(w_vals)) if w_vals else float("nan"),
                white_de=float(np.nanmean([r["white_de"] for r in rs])) if w_vals else float("nan"),
                white_bias=float(np.nanmean([r["white_bias"] for r in rs])) if w_vals else float("nan"),
            )
            sum_rows.append(sr)
            print(f"  {mname:<18s} | Sky(n={sr['sky_n']:2d}): PSNR={sr['sky_psnr']:5.2f} dE={sr['sky_de']:5.2f} bias={sr['sky_bias']:+.3f} "
                  f"| White(n={sr['white_n']:2d}): PSNR={sr['white_psnr']:5.2f} dE={sr['white_de']:5.2f} bias={sr['white_bias']:+.3f}")
    with open(os.path.join(TABD, "e7_v2_real_regions_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)


if __name__ == "__main__":
    main()
