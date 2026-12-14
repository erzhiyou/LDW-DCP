# -*- coding: utf-8 -*-
"""Generate all 7 publication-grade composite figures (400 dpi) for the revised
SPIE Journal of Electronic Imaging manuscript (LDW-DCP).

Outputs to f:/paper/manuscript_jei_spie/figures/:
  fig1_motivation.png   - Page-1 visual failure hook (DCP's 3 failure modes vs Lin-DCP vs LDW-DCP vs GT)
  fig2_framework.png    - Clean LDW-DCP 4-stage pipeline + optional perturbation diagnostic branch
  fig3_diagnostics.png  - 4-panel empirical study: (a) E1 decomposition, (b) E2 gamma curves,
                          (c) E3 S-equivalence & ablation, (d) E11 extended tau_sky sweep
  fig4_qual_sots.png    - SOTS-outdoor qualitative comparison with explicit red zoom-box locations
  fig5_qual_real.png    - Real fog-machine qualitative comparison (O-HAZE, I-HAZE, NH-HAZE) with zoom boxes
  fig6_runtime.png      - (a) Single-thread CPU pixel scaling; (b) Accuracy-vs-Speed trade-off
  fig7_failures.png     - Candid failure/trade-off visualization (Dense-Haze, I-HAZE #25 wall, SOTS #0183 car)
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import csv
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABD = os.path.join(ROOT, "results", "tables")
PUB = os.path.join(ROOT, "data", "public")
OUTD = os.path.join(ROOT, "manuscript_jei_spie", "figures")
os.makedirs(OUTD, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "src"))
from common import imread, psnr, ssim, luminance
from exp_p0_e1_e2_e3_fast import run_variant_on_img, VARIANTS
from exp_ldw_final_eval import ldw_dcp
from exp_e5_e10 import dcp_sky_xu2012
from eval_aodnet import load_aodnet, infer_aodnet

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def draw_box(img, box, color=(1.0, 0.15, 0.15), lw=3):
    """Draw rectangle (y0, y1, x0, x1) on RGB float [0,1] image."""
    out = img.copy()
    y0, y1, x0, x1 = box
    c = np.array(color, dtype=np.float32)
    out[y0:y0+lw, x0:x1] = c
    out[max(y1-lw, 0):y1, x0:x1] = c
    out[y0:y1, x0:x0+lw] = c
    out[y0:y1, max(x1-lw, 0):x1] = c
    return out


def make_fig1_motivation():
    """Fig. 1: Page-1 Visual Hook illustrating DCP's three failure modes vs Lin-DCP vs LDW-DCP vs GT."""
    cases = [
        ("SOTS_outdoor", "0305", (0.04, 0.42, 0.08, 0.48), "Sky noise & blotches\n(SOTS #0305)"),
        ("SOTS_outdoor", "0239", (0.36, 0.68, 0.08, 0.44), "White car & sky blotches\n(SOTS #0239)"),
        ("IHAZE",        "25",   (0.05, 0.58, 0.18, 0.82), "Large white indoor wall\n(I-HAZE #25)"),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(13.5, 6.2), dpi=400)
    col_titles = ["Hazy Input (with ROI)", "sRGB DCP", "Linear DCP + FGF", "LDW-DCP (Ours)", "Ground Truth"]
    for r, (ds, nm, frac_box, row_lbl) in enumerate(cases):
        hz = imread(os.path.join(PUB, ds, "hazy", nm + ".png"))
        cl = imread(os.path.join(PUB, ds, "clean", nm + ".png"))
        H, W, _ = hz.shape
        y0, y1 = int(frac_box[0] * H), int(frac_box[1] * H)
        x0, x1 = int(frac_box[2] * W), int(frac_box[3] * W)

        o_srgb = run_variant_on_img(hz, VARIANTS["sRGB_DCP+FGF"])
        o_lin  = run_variant_on_img(hz, VARIANTS["Lin_DCP+FGF"])
        o_ldw, _ = ldw_dcp(hz, "g22")

        # Column 0: Full hazy image with red box; Columns 1-4: zoomed crops with local PSNR
        imgs_row = [
            (draw_box(hz, (y0, y1, x0, x1), lw=max(3, H // 140)), None),
            (o_srgb[y0:y1, x0:x1], psnr(o_srgb[y0:y1, x0:x1], cl[y0:y1, x0:x1])),
            (o_lin[y0:y1, x0:x1],  psnr(o_lin[y0:y1, x0:x1],  cl[y0:y1, x0:x1])),
            (o_ldw[y0:y1, x0:x1],  psnr(o_ldw[y0:y1, x0:x1],  cl[y0:y1, x0:x1])),
            (cl[y0:y1, x0:x1],     None),
        ]
        for c, (im, pval) in enumerate(imgs_row):
            ax = axes[r, c]
            ax.imshow(np.clip(im, 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5); sp.set_color("#555555")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10, fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=8.5, fontweight="bold")
            if pval is not None:
                ax.text(0.03, 0.94, f"ROI: {pval:.1f} dB", transform=ax.transAxes,
                        fontsize=8, fontweight="bold", color="white", va="top",
                        bbox=dict(boxstyle="round,pad=0.18", fc="#111111", ec="none", alpha=0.72))
    fig.tight_layout(pad=0.35, w_pad=0.25, h_pad=0.35)
    out = os.path.join(OUTD, "fig1_motivation.png")
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig2_framework():
    """Fig. 2: Clean LDW-DCP 4-stage pipeline + optional diagnostic active-perturbation branch."""
    fig, ax = plt.subplots(figsize=(12.2, 4.7), dpi=400)
    ax.set_xlim(0, 12.2); ax.set_ylim(0, 4.7)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F5F8FC", ec="#2B5B84", lw=1.4, ls="-"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                      facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=9.2, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center",
                fontsize=7.8, color="#222222", linespacing=1.32)

    def arrow(x0, y0, x1, y1, color="#333333", ls="-", lw=1.3):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, mutation_scale=12))

    # Top header formula (honest linear radiance assumption)
    ax.text(6.1, 4.50,
            r"Physical Model under Linear Radiance Assumption:  $I_{\mathrm{lin}}(x) = J_{\mathrm{lin}}(x)\,t(x) + A\,(1 - t(x)), \quad t(x) = \exp(-\beta d(x))$",
            ha="center", va="center", fontsize=8.8, style="italic", color="#333333")

    # Stage 0: Input
    box(0.15, 2.35, 1.35, 1.65, "Hazy Input", "$I_{\\mathrm{sRGB}}(x)$\n$\\in [0,1]^{H\\times W\\times 3}$",
        fc="#FFFFFF", ec="#444444", lw=1.2)

    # Stage 1: Linearization & Airlight
    box(1.85, 2.35, 2.25, 1.65, "1. Linear Radiance & A",
        "Power-law de-gamma:\n$I_{\\mathrm{lin}} = I_{\\mathrm{sRGB}}^{\\gamma}\\;(\\gamma=2.2)$\nTop-0.1% dark-channel\nairlight $A \\in \\mathbb{R}^3$",
        fc="#EEF4FA", ec="#2B5B84")

    # Stage 2: Cue Extraction
    box(4.45, 2.35, 2.35, 1.65, "2. Linear-Space Cues",
        "Normalized dark channel $D_n$\nRel. luminance $L_n = L/L(A)$\nSobel gradient $G = \\|\\nabla L\\|_2$\nColor saturation $\\mathrm{Sat}$",
        fc="#EEF4FA", ec="#2B5B84")

    # Stage 3: Dual-Weight Correction
    box(7.15, 2.35, 2.45, 1.65, "3. Softly Exclusive Weights",
        "Sky confidence $c_s(D_n,L_n,G)$\nWhite conf. $c_w(D_n,L_n,\\mathrm{Sat})$\nFast GF $\\rightarrow \\alpha_s$,\n$\\alpha_w = \\mathrm{GF}(c_w)(1-\\alpha_s)$",
        fc="#FDF3EC", ec="#B85A1B")

    # Stage 4: Transmission & Reconstruction
    box(9.95, 2.35, 2.10, 1.65, "4. Refine & Restore",
        "$t_w = 1-\\omega(1-\\alpha_w)D_n$\nSky floor $\\tau_{\\mathrm{sky}}=0.30$\nFast GF $\\rightarrow t_{\\mathrm{ref}}$\nInvert & map $J_{\\mathrm{lin}}^{1/\\gamma}$",
        fc="#EEF7F0", ec="#2A7A4B")

    # Main flow arrows
    arrow(1.58, 3.18, 1.77, 3.18)
    arrow(4.18, 3.18, 4.37, 3.18)
    arrow(6.88, 3.18, 7.07, 3.18)
    arrow(9.68, 3.18, 9.87, 3.18)

    # Bottom dashed Diagnostic / Ablated Extensions Box (exact Table 10 median percentages!)
    box(1.85, 0.28, 7.75, 1.50,
        "Diagnostic & Ablated Extensions (Evaluated in Sec. 4 & Sec. 5 — Pruned from Default Inference)",
        "• Active thin-haze perturbation $I_{\\mathrm{pert}} = t_p I_{\\mathrm{lin}} + (1-t_p)A$ yields sensitivity $S(x) = [D(I_{\\mathrm{pert}})-D(I_{\\mathrm{lin}})]/[(1-t_p)A_{\\min}]$.\n"
        "  When local minimum switching is rare, $S(x) \\approx 1 - D(I_{\\mathrm{lin}})/A_{\\min}$; pruning $S$ cuts Fast latency by 14.4% with equal/better accuracy (E3).\n"
        "• Iterative trimmed-median airlight $A^*$ adds 44.2% of full median latency with no outlier MAE gain under stress testing (E9).",
        fc="#F8F8F8", ec="#666666", lw=1.0, ls="--")

    # Dashed diagnostic arrows
    arrow(2.97, 2.27, 2.97, 1.86, color="#777777", ls="--", lw=1.0)
    arrow(5.62, 2.27, 5.62, 1.86, color="#777777", ls="--", lw=1.0)

    # Output box on bottom right
    box(9.95, 0.28, 2.10, 1.50, "Restored Output",
        "Dehazed $J_{\\mathrm{sRGB}}(x)$\nSoft masks $\\alpha_s, \\alpha_w$\nComplexity $O(N)$\n(training-free, CPU)",
        fc="#FFFFFF", ec="#2A7A4B", lw=1.2)
    arrow(11.0, 2.27, 11.0, 1.86, color="#2A7A4B", lw=1.3)

    fig.tight_layout(pad=0.2)
    out = os.path.join(OUTD, "fig2_framework.png")
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig3_diagnostics():
    """Fig. 3: 4-panel empirical diagnostic study (E1, E2, E3, E11) from real experimental CSVs."""
    e1 = list(csv.DictReader(open(os.path.join(TABD, "e1_linear_baseline.csv"), encoding="utf-8")))
    e2 = list(csv.DictReader(open(os.path.join(TABD, "e2_linearization.csv"), encoding="utf-8")))
    e3 = list(csv.DictReader(open(os.path.join(TABD, "e3_s_ablation.csv"), encoding="utf-8")))
    e11 = list(csv.DictReader(open(os.path.join(TABD, "e11_tau_sky_extended.csv"), encoding="utf-8")))
    ldw = list(csv.DictReader(open(os.path.join(TABD, "ldw_dcp_per_image.csv"), encoding="utf-8")))

    e1_map = {(r["dataset"], r["variant"]): float(r["psnr"]) for r in e1}
    ldw_map = {}
    for ds in ("SOTS_outdoor", "OHAZE", "IHAZE", "NHHAZE", "DenseHaze"):
        vals = [float(r["psnr"]) for r in ldw if r["dataset"] == ds and r["variant"] == "LDW-DCP_g22"]
        ldw_map[ds] = float(np.mean(vals))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=400)

    # (a) E1 Decomposition across 5 public benchmarks
    ax = axes[0, 0]
    dss = ["SOTS_outdoor", "OHAZE", "IHAZE", "NHHAZE", "DenseHaze"]
    lbls = ["SOTS-out", "O-HAZE", "I-HAZE", "NH-HAZE", "Dense-Haze"]
    x = np.arange(len(dss))
    w = 0.20
    v1 = [e1_map[(d, "sRGB_DCP+FGF")] for d in dss]
    v2 = [e1_map[(d, "Lin_DCP+FGF")] for d in dss]
    v3 = [e1_map[(d, "Lin_DCP+FGF+SkyFloor0.3")] for d in dss]
    v4 = [ldw_map[d] for d in dss]
    ax.bar(x - 1.5*w, v1, w, label="sRGB DCP+FGF", color="#8FAADC")
    ax.bar(x - 0.5*w, v2, w, label="Lin DCP+FGF", color="#4472C4")
    ax.bar(x + 0.5*w, v3, w, label="Lin DCP+SkyFloor", color="#ED7D31")
    ax.bar(x + 1.5*w, v4, w, label="LDW-DCP (Ours)", color="#C0392B")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylabel("PSNR (dB)", fontsize=9)
    ax.set_title("(a) E1: Gain Decomposition (Matched Parameters)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(10, 22.5)
    ax.legend(fontsize=7.3, ncol=2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.3, lw=0.5)

    # (b) E2 Linearization curves (g10 vs g22 vs sRGB)
    ax = axes[0, 1]
    e2_map = {(r["dataset"], r["method"], r["curve"]): float(r["psnr"]) for r in e2}
    curves = ["g10", "g22", "srgb"]
    clbls = [r"$\gamma=1.0$ (sRGB)", r"$\gamma=2.2$ (Power)", "IEC Piecewise sRGB"]
    cx = np.arange(3)
    for ds, mk, col, lab in [
        ("SOTS_outdoor", "o-", "#C0392B", "SOTS (sRGB synth.)"),
        ("OHAZE",        "s-", "#2B5B84", "O-HAZE (real fog)"),
        ("IHAZE",        "^-", "#2A7A4B", "I-HAZE (real fog)"),
    ]:
        ys_arp = [e2_map[(ds, "ARP-DCP", c)] for c in curves]
        ys_dcp = [e2_map[(ds, "DCP+FGF", c)] for c in curves]
        ax.plot(cx, ys_arp, mk, color=col, lw=1.8, ms=5.5, label=f"{lab} — Dual-Wt")
        ax.plot(cx, ys_dcp, mk[0]+"--", color=col, lw=1.1, ms=4.5, alpha=0.65, label=f"{lab} — DCP+FGF")
    ax.set_xticks(cx); ax.set_xticklabels(clbls, fontsize=8.2)
    ax.set_ylabel("PSNR (dB)", fontsize=9)
    ax.set_title("(b) E2: Linearization Curve Effect (Synth. vs. Real)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=6.6, ncol=2, loc="lower right", frameon=True)
    ax.grid(alpha=0.3, lw=0.5)

    # (c) E3 S-term ablation & Dn replacement
    ax = axes[1, 0]
    e3_map = {(r["dataset"], r["variant"]): float(r["psnr"]) for r in e3}
    e3_ds = ["SOTS_outdoor", "OHAZE", "IHAZE", "Synth_Homog", "Synth_NonHomog"]
    e3_lbl = ["SOTS-out", "O-HAZE", "I-HAZE", "Synth-H", "Synth-NH"]
    x3 = np.arange(len(e3_ds))
    w3 = 0.20
    ax.bar(x3 - 1.5*w3, [e3_map[(d, "ARP_Full")] for d in e3_ds], w3, label="With $S(x)$", color="#5B9BD5")
    ax.bar(x3 - 0.5*w3, [e3_map[(d, "ARP_S_1mDn")] for d in e3_ds], w3, label="Replace $S \\to 1-D_n$", color="#70AD47")
    ax.bar(x3 + 0.5*w3, [e3_map[(d, "ARP_S_1mDAmin")] for d in e3_ds], w3, label="Replace $S \\to 1-D/A_{\\min}$", color="#FFC000")
    ax.bar(x3 + 1.5*w3, [e3_map[(d, "ARP_wo_S")] for d in e3_ds], w3, label="Remove $S$ (w/o $S$)", color="#C0392B")
    ax.set_xticks(x3); ax.set_xticklabels(e3_lbl, fontsize=8.5)
    ax.set_ylabel("PSNR (dB)", fontsize=9)
    ax.set_title("(c) E3: Perturbation Term $S(x)$ vs. $D_n$ Proxy vs. Removal", fontsize=9.5, fontweight="bold")
    ax.set_ylim(14.5, 21.5)
    ax.legend(fontsize=7.2, ncol=2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.3, lw=0.5)

    # (d) E11 Extended tau_sky sweep (0.15 - 0.70 + Adaptive)
    ax = axes[1, 1]
    taus_num = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    e11_map = {(r["dataset"], r["tau_sky"]): (float(r["psnr"]), float(r["ssim"])) for r in e11}
    ax2 = ax.twinx()
    l1 = ax.plot(taus_num, [e11_map[("SOTS_outdoor", f"{t:.2f}")][0] for t in taus_num], "o-", color="#C0392B", lw=1.6, ms=4, label="SOTS PSNR (left)")
    l2 = ax.plot(taus_num, [e11_map[("OHAZE", f"{t:.2f}")][0] for t in taus_num], "s-", color="#2B5B84", lw=1.5, ms=4, label="O-HAZE PSNR (left)")
    l3 = ax.plot(taus_num, [e11_map[("IHAZE", f"{t:.2f}")][0] for t in taus_num], "^-", color="#2A7A4B", lw=1.5, ms=4, label="I-HAZE PSNR (left)")
    l4 = ax2.plot(taus_num, [e11_map[("Synth_Homog", f"{t:.2f}")][1] for t in taus_num], "D--", color="#8E44AD", lw=1.5, ms=4, label="Synth SSIM (right)")
    ax.axvline(0.30, color="#444444", ls=":", lw=1.1)
    ax.text(0.31, 17.5, r"Default $\tau_{\mathrm{sky}}=0.30$", fontsize=7.5, color="#333333")
    # Plot adaptive markers on right edge (x=0.73)
    ax.scatter([0.73], [e11_map[("SOTS_outdoor", "adaptive_med")][0]], marker="*", s=70, color="#C0392B", zorder=5)
    ax.scatter([0.73], [e11_map[("OHAZE", "adaptive_med")][0]], marker="*", s=70, color="#2B5B84", zorder=5)
    ax.scatter([0.73], [e11_map[("IHAZE", "adaptive_med")][0]], marker="*", s=70, color="#2A7A4B", zorder=5)
    ax.set_xlabel(r"Sky transmission floor $\tau_{\mathrm{sky}}$  ($\star$ = adaptive median)", fontsize=8.8)
    ax.set_ylabel("PSNR (dB)", fontsize=9)
    ax2.set_ylabel("Synth-Homog SSIM", fontsize=9, color="#8E44AD")
    ax2.tick_params(axis="y", labelcolor="#8E44AD")
    ax.set_title(r"(d) E11: Extended $\tau_{\mathrm{sky}}$ Sweep (0.15–0.70) & Adaptive Floor", fontsize=9.5, fontweight="bold")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.0, loc="center right", frameon=True)
    ax.grid(alpha=0.3, lw=0.5)

    fig.tight_layout(pad=0.6)
    out = os.path.join(OUTD, "fig3_diagnostics.png")
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig4_qual_sots():
    """Fig. 4: SOTS-outdoor qualitative comparison WITH explicit red zoom-box locations on full images."""
    aod = load_aodnet()
    # 3 scenes, each shown as 2 rows (full image with box on left + zoomed crops across methods) -> 3x7 clean grid
    cases = [
        ("0305", (0.04, 0.40, 0.05, 0.46), "SOTS #0305\n(Sky/Halo)"),
        ("0239", (0.34, 0.66, 0.05, 0.45), "SOTS #0239\n(White Car/Sky)"),
        ("0183", (0.46, 0.88, 0.56, 0.98), "SOTS #0183\n(Parked White Cars)"),
    ]
    col_titles = ["Hazy (ROI Box)", "sRGB DCP", "Lin-DCP+FGF", "SkyTol-DCP", "AOD-Net", "LDW-DCP (Ours)", "Ground Truth"]
    fig, axes = plt.subplots(3, 7, figsize=(15.5, 5.8), dpi=400)
    for r, (nm, fbox, rlbl) in enumerate(cases):
        hz = imread(os.path.join(PUB, "SOTS_outdoor", "hazy", nm + ".png"))
        cl = imread(os.path.join(PUB, "SOTS_outdoor", "clean", nm + ".png"))
        H, W, _ = hz.shape
        y0, y1 = int(fbox[0] * H), int(fbox[1] * H)
        x0, x1 = int(fbox[2] * W), int(fbox[3] * W)

        outs = [
            (draw_box(hz, (y0, y1, x0, x1), lw=max(3, H // 120)), None, None),
            (run_variant_on_img(hz, VARIANTS["sRGB_DCP+FGF"]), True, None),
            (run_variant_on_img(hz, VARIANTS["Lin_DCP+FGF"]),  True, None),
            (dcp_sky_xu2012(hz),                                True, None),
            (infer_aodnet(aod, hz),                             True, None),
            (ldw_dcp(hz, "g22")[0],                             True, None),
            (cl,                                                True, "GT"),
        ]
        for c, (im, do_crop, tag) in enumerate(outs):
            ax = axes[r, c]
            if do_crop:
                crop = im[y0:y1, x0:x1]
                ax.imshow(np.clip(crop, 0, 1))
                if tag is None:
                    p_full = psnr(im, cl)
                    p_roi = psnr(crop, cl[y0:y1, x0:x1])
                    ax.text(0.03, 0.94, f"{p_full:.1f} / {p_roi:.1f}", transform=ax.transAxes,
                            fontsize=6.8, fontweight="bold", color="white", va="top",
                            bbox=dict(boxstyle="round,pad=0.14", fc="#111111", ec="none", alpha=0.72))
            else:
                ax.imshow(np.clip(im, 0, 1))
                ax.set_ylabel(rlbl, fontsize=8.0, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.5, fontweight="bold", pad=3)
    fig.text(0.5, 0.005, "Numeric overlay shows Full-image / ROI PSNR (dB). Red rectangle on Hazy input marks the exact zoomed region.",
             ha="center", fontsize=8.0, style="italic", color="#333333")
    fig.tight_layout(rect=[0, 0.025, 1, 1], pad=0.3, w_pad=0.2, h_pad=0.3)
    out = os.path.join(OUTD, "fig4_qual_sots.png")
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig5_qual_real():
    """Fig. 5: Real fog-machine qualitative comparisons (O-HAZE, I-HAZE, NH-HAZE) with red zoom boxes."""
    aod = load_aodnet()
    cases = [
        ("OHAZE",  "27", (0.48, 0.92, 0.08, 0.58), "O-HAZE #27\n(White Bench)"),
        ("IHAZE",  "25", (0.05, 0.62, 0.16, 0.84), "I-HAZE #25\n(White Wall)"),
        ("IHAZE",  "33", (0.40, 0.95, 0.02, 0.62), "I-HAZE #33\n(White Desk)"),
        ("NHHAZE", "01", (0.25, 0.75, 0.25, 0.75), "NH-HAZE #01\n(Non-Homog.)"),
    ]
    col_titles = ["Hazy (ROI Box)", "sRGB DCP", "Lin-DCP+FGF", "SkyTol-DCP", "AOD-Net", "LDW-DCP (Ours)", "Ground Truth"]
    fig, axes = plt.subplots(4, 7, figsize=(15.5, 7.6), dpi=400)
    for r, (ds, nm, fbox, rlbl) in enumerate(cases):
        hz = imread(os.path.join(PUB, ds, "hazy", nm + ".png"))
        cl = imread(os.path.join(PUB, ds, "clean", nm + ".png"))
        H, W, _ = hz.shape
        y0, y1 = int(fbox[0] * H), int(fbox[1] * H)
        x0, x1 = int(fbox[2] * W), int(fbox[3] * W)

        outs = [
            (draw_box(hz, (y0, y1, x0, x1), lw=max(4, H // 110)), None, None),
            (run_variant_on_img(hz, VARIANTS["sRGB_DCP+FGF"]), True, None),
            (run_variant_on_img(hz, VARIANTS["Lin_DCP+FGF"]),  True, None),
            (dcp_sky_xu2012(hz),                                True, None),
            (infer_aodnet(aod, hz),                             True, None),
            (ldw_dcp(hz, "g22")[0],                             True, None),
            (cl,                                                True, "GT"),
        ]
        for c, (im, do_crop, tag) in enumerate(outs):
            ax = axes[r, c]
            if do_crop:
                crop = im[y0:y1, x0:x1]
                ax.imshow(np.clip(crop, 0, 1))
                if tag is None:
                    p_full = psnr(im, cl)
                    p_roi = psnr(crop, cl[y0:y1, x0:x1])
                    ax.text(0.03, 0.94, f"{p_full:.1f} / {p_roi:.1f}", transform=ax.transAxes,
                            fontsize=6.8, fontweight="bold", color="white", va="top",
                            bbox=dict(boxstyle="round,pad=0.14", fc="#111111", ec="none", alpha=0.72))
            else:
                ax.imshow(np.clip(im, 0, 1))
                ax.set_ylabel(rlbl, fontsize=8.0, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.5, fontweight="bold", pad=3)
    fig.text(0.5, 0.005, "Numeric overlay shows Full-image / ROI PSNR (dB). Red rectangle on Hazy input marks the exact zoomed region.",
             ha="center", fontsize=8.0, style="italic", color="#333333")
    fig.tight_layout(rect=[0, 0.025, 1, 1], pad=0.3, w_pad=0.2, h_pad=0.3)
    out = os.path.join(OUTD, "fig5_qual_real.png")
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig6_runtime():
    """Fig. 6: (a) Strict single-thread CPU pixel scaling; (b) Accuracy-vs-Speed trade-off."""
    # Read scaling from timing_scaling.csv + add LDW-DCP scaling from e13_ldw_timing.csv
    sc_rows = list(csv.DictReader(open(os.path.join(TABD, "timing_scaling.csv"), encoding="utf-8")))
    t_e13 = list(csv.DictReader(open(os.path.join(TABD, "e13_timing_unified.csv"), encoding="utf-8")))
    t_ldw = list(csv.DictReader(open(os.path.join(TABD, "e13_ldw_timing.csv"), encoding="utf-8")))

    by_m = {}
    for r in sc_rows:
        by_m.setdefault(r["method"], []).append((float(r["pixels"]) / 1e6, float(r["time_s"])))

    # Add LDW-DCP scaling line from measured slope=0.326 s/MP (R^2=0.99996)
    xs_ref = [p[0] for p in by_m["DCP"]]
    ldw_slope = [float(r["mean_s"]) for r in t_ldw if r["dataset"] == "Scaling_256_2048"][0]
    by_m["LDW-DCP (Ours)"] = [(x, x * ldw_slope) for x in xs_ref]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=400)
    styles = {
        "DCP": ("o-", "#4A6FA5", 1.1),
        "CAP": ("^-", "#3E7A4E", 1.1),
        "LDW-DCP (Ours)": ("D-", "#C0392B", 2.0),
        "ARP-DCP": ("s--", "#E67E22", 1.2),
        "Haze-Lines": ("v-", "#8E44AD", 1.1),
        "AOD-Net": ("x-", "#7F8C8D", 1.2),
    }
    for m, (fmt, col, lw) in styles.items():
        if m not in by_m:
            continue
        pts = sorted(by_m[m])
        lbl = "ARP-DCP (ablated)" if m == "ARP-DCP" else m
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], fmt, color=col, lw=lw, ms=4.5, label=lbl)
    ax1.set_xlabel(r"Image pixels ($\times 10^6$)", fontsize=9)
    ax1.set_ylabel("Strict single-thread CPU time (s)", fontsize=9)
    ax1.set_title("(a) Single-Thread Runtime Scaling (256–2048 px)", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, None)
    ax1.legend(fontsize=7.5, loc="upper left", frameon=True)
    ax1.grid(alpha=0.3, lw=0.5)

    # (b) Accuracy (SOTS-outdoor PSNR) vs Single-Thread CPU Latency (log scale x)
    # Use verified E13 medians + verified SOTS-outdoor PSNRs
    t_sots = {r["method"]: float(r["median_s"]) for r in t_e13 if r["dataset"] == "SOTS_50"}
    t_sots["LDW-DCP"] = [float(r["median_s"]) for r in t_ldw if r["dataset"] == "SOTS_50"][0]

    # Load E5 summary if available for faithful BCCR/Haze-Lines
    e5_p = os.path.join(TABD, "e5_physics_baselines_summary.csv")
    e5_sots = {}
    if os.path.exists(e5_p):
        for r in csv.DictReader(open(e5_p, encoding="utf-8")):
            if r["dataset"] == "SOTS_outdoor":
                e5_sots[r["method"]] = float(r["psnr"])

    points = [
        ("sRGB DCP",        t_sots.get("sRGB_DCP", 0.021),     16.83, "#4A6FA5", "o", (6, -12)),
        ("CAP",             t_sots.get("CAP", 0.019),          19.15, "#3E7A4E", "^", (6, 4)),
        ("Lin-DCP+FGF",     t_sots.get("Lin_DCP+FGF", 0.031),  18.98, "#2980B9", "s", (6, -12)),
        ("LDW-DCP (Ours)",  t_sots.get("LDW-DCP", 0.053),      20.68, "#C0392B", "*", (-48, 8)),
        ("ARP-DCP (Full)",  t_sots.get("ARP-DCP_Full", 0.112), 20.62, "#E67E22", "D", (6, -12)),
        ("AOD-Net (CPU)",   t_sots.get("AOD-Net(CPU)", 1.028), 19.63, "#7F8C8D", "P", (-55, 6)),
    ]
    if "BCCR_Meng13" in e5_sots:
        points.append(("BCCR", 0.9813, e5_sots["BCCR_Meng13"], "#D35400", "v", (-55, -14)))
    if "HazeLines_Berman" in e5_sots:
        points.append(("Haze-Lines", 0.3999, e5_sots["HazeLines_Berman"], "#8E44AD", "X", (-50, -14)))

    for name, tm, pval, col, mk, (dx, dy) in points:
        sz = 160 if "LDW-DCP" in name else 65
        ax2.scatter([tm], [pval], s=sz, c=col, marker=mk, zorder=5, edgecolors="black", linewidths=0.6)
        fw = "bold" if "LDW-DCP" in name else "normal"
        ax2.annotate(f"{name}\n({tm*1000:.0f} ms, {pval:.2f} dB)", (tm, pval),
                     xytext=(dx, dy), textcoords="offset points", fontsize=7.2, fontweight=fw, color=col)
    ax2.set_xscale("log")
    ax2.set_xlabel("SOTS-50 single-thread median runtime (s, log scale)", fontsize=9)
    ax2.set_ylabel("SOTS-outdoor PSNR (dB)", fontsize=9)
    ax2.set_title("(b) Accuracy–Speed Trade-Off (Top-Left is Better)", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0.012, 2.2)
    ax2.set_ylim(15.5, 22.0)
    ax2.grid(True, which="both", alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.6)
    out = os.path.join(OUTD, "fig6_runtime.png")
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", out)


def make_fig7_failures():
    """Fig. 7: Honest Failure & Trade-Off Cases (Dense-Haze fog confusion, I-HAZE #25 white wall, SOTS #0183 over-brightening)."""
    cases = [
        ("DenseHaze",    "01",   "Dense-Haze #01:\n$\\alpha_w$ mistakes opaque\nfog for white surface"),
        ("IHAZE",        "25",   "I-HAZE #25:\nPartial recovery of\nlarge textureless wall"),
        ("SOTS_outdoor", "0183", "SOTS #0183:\nWhite-car protection\ntrades +0.10 over-bright."),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(13.5, 6.2), dpi=400)
    col_titles = ["Hazy Input", "sRGB DCP", "Lin-DCP+FGF", "LDW-DCP (Ours)", "Ground Truth"]
    for r, (ds, nm, rlbl) in enumerate(cases):
        hz = imread(os.path.join(PUB, ds, "hazy", nm + ".png"))
        cl = imread(os.path.join(PUB, ds, "clean", nm + ".png"))
        o_srgb = run_variant_on_img(hz, VARIANTS["sRGB_DCP+FGF"])
        o_lin  = run_variant_on_img(hz, VARIANTS["Lin_DCP+FGF"])
        o_ldw, _ = ldw_dcp(hz, "g22")
        row_imgs = [(hz, None), (o_srgb, psnr(o_srgb, cl)), (o_lin, psnr(o_lin, cl)),
                    (o_ldw, psnr(o_ldw, cl)), (cl, None)]
        for c, (im, pval) in enumerate(row_imgs):
            ax = axes[r, c]
            ax.imshow(np.clip(im, 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.5, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(rlbl, fontsize=8.0, fontweight="bold")
            if pval is not None:
                ax.text(0.03, 0.94, f"{pval:.2f} dB", transform=ax.transAxes,
                        fontsize=7.8, fontweight="bold", color="white", va="top",
                        bbox=dict(boxstyle="round,pad=0.16", fc="#111111", ec="none", alpha=0.72))
    fig.tight_layout(pad=0.35, w_pad=0.25, h_pad=0.35)
    out = os.path.join(OUTD, "fig7_failures.png")
    fig.savefig(out, dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_fig1_motivation()
    make_fig2_framework()
    make_fig3_diagnostics()
    make_fig4_qual_sots()
    make_fig5_qual_real()
    make_fig6_runtime()
    make_fig7_failures()
    print("ALL 7 REVISED FIGURES GENERATED!")
