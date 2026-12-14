# LDW-DCP: Linear-Space Dual-Weight Dark Channel Prior

Official reference code, baseline scripts, synthetic benchmark generator, audited regional evaluation protocol, and dataset pairing manifests for:

> **Single-image dehazing via linear-space dual-weight transmission correction and failure analysis of the dark channel prior**
> Haoxiang Fu, Nanjing Xiaozhuang University
> *Submitted to SPIE Journal of Electronic Imaging (JEI)*

---

## Overview

**LDW-DCP** is a lightweight, training-free, $O(N)$ single-image dehazing algorithm that operates in power-law linearized radiance space ($\gamma = 2.2$) and constructs two softly exclusive, fast-guided correction weights ($\alpha_s$ for flat sky transmission flooring and $\alpha_w$ for nearby low-saturation bright-surface protection) from four physical cues: normalized dark channel $D_n$, relative luminance $L_n$, Sobel gradient magnitude $G$, and color saturation $\mathrm{Sat}$.

Key findings documented in the paper:
- **Linearization vs. Dual Weights (E1–E2):** Power-law linearization ($\gamma=2.2$) accounts for most full-image PSNR gains over sRGB DCP on real fog-machine datasets (O-HAZE, I-HAZE, NH-HAZE), whereas dual-weight correction adds strong local gains on sky and white-object failure zones.
- **Regional Fidelity & Noise Suppression (E7–E8):** Across 45 visually audited public scenes, LDW-DCP achieves **24.05 dB** on sky and **20.79 dB** on white objects (vs. 19.32 / 17.90 dB for linear DCP + fixed sky floor), cutting synthetic sky noise amplification from $6.69\times$ to **$1.91\times$**, at the honest trade-off of slightly elevated depth-edge overshoot.
- **Diagnostic Pruning & Speed (E3, E9, E13):** Analytically and empirically pruning both active thin-haze perturbation $S(x)$ and iterative drift airlight $A^*$ yields a **$2.10\times$** single-thread CPU speedup (**0.053 s/frame** median on SOTS-50, $O(N)$ slope `0.326 s/Mpixel`, $R^2=0.99996$).

---

## Repository Structure

```text
LDW-DCP/
├── ldw_dcp.py                   # Standalone LDW-DCP implementation + CLI
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
├── src/
│   ├── common.py                # Image I/O, linear/sRGB, dark channel, FGF, PSNR/SSIM/CIEDE2000
│   ├── arp_dcp.py               # Diagnostic +S and +A* extensions (ablated in Sec. 4.3 & Sec. 5)
│   ├── baselines.py             # Classical DCP, CAP baselines
│   ├── eval_aodnet.py           # Official pretrained AOD-Net CPU evaluator
│   ├── synth.py                 # Procedural linear-space synthetic benchmark generator
│   ├── exp_p0_e1_e2_e3_fast.py  # E1 (linear baseline), E2 (gamma curves), E3 (S ablation), E4 (ablation)
│   ├── exp_p0_e6_e5dcp.py       # E5 (DCP implementation audit) & E6 (paired statistical tests)
│   ├── exp_e5_e10.py            # E5 faithful BCCR / Haze-Lines / SkyTol / MinFus & E10 sensitivity/transfer
│   ├── exp_e6_ldw_stats.py      # E6 Wilcoxon + bootstrap 95% CI for LDW-DCP
│   ├── exp_e7_v2_clean.py       # E7 45-scene clean-GT regional evaluation & mask audit
│   ├── exp_p1_suite.py          # E8 (noise/halo), E9 (A* stress), E11 (tau_sky), E12 (Dense-Haze oracle A), E13
│   ├── exp_ldw_final_eval.py    # Default LDW-DCP evaluation across all 7 splits, P2 robustness, E13 timing
│   ├── exp_final_polish.py      # Tuned linear DCP, IPOL-capped DCP, Lin-DCP+SkyFloor addenda
│   └── make_revised_figures.py  # Reproduces paper Figures 1–7
├── dataset_lists/               # Exact dataset pairing manifests & subset indices
├── e7_masks/                    # Visually audited 45-scene E7 mask contact sheet
├── weights/                     # Official AOD-Net pretrained weights (8.6 KB)
└── results/tables/              # Precomputed CSV tables for Experiments E1–E13 and P2
```

---

## Installation

Tested on Python 3.9.19 (Windows/Linux, CPU-only):

```bash
pip install -r requirements.txt
```

---

## Quick Start (Single-Image Dehazing)

```bash
# Default LDW-DCP (gamma=2.2, omega=0.95, tau_sky=0.30)
python ldw_dcp.py --input path/to/hazy.png --output path/to/dehazed.png

# Save soft sky weight (alpha_s), white-object weight (alpha_w), and refined transmission (t_ref)
python ldw_dcp.py --input path/to/hazy.png --output path/to/dehazed.png --save-maps ./maps_out

# Optional piecewise IEC sRGB linearization curve
python ldw_dcp.py --input path/to/hazy.png --output path/to/dehazed.png --curve srgb
```

Python API:

```python
from ldw_dcp import imread_rgb, imwrite_rgb, ldw_dcp

hazy = imread_rgb("hazy.png")
dehazed, aux = ldw_dcp(hazy, curve="g22", return_aux=True)
imwrite_rgb("dehazed.png", dehazed)
```

---

## Reproducing Paper Experiments

1. **Synthetic Benchmark (80 val / 200 Synth-Homog / 120 Synth-NonHomog):**
   ```bash
   python src/synth.py
   ```
2. **Public Benchmarks:** Download the five public benchmarks from their official releases and place them under `data/public/<DATASET>/{hazy,clean}/` matching the exact pairings in `dataset_lists/`:
   - **SOTS-outdoor** (RESIDE): 500 hazy images / 492 unique GTs (`dataset_lists/SOTS_outdoor_500.json`)
   - **O-HAZE** (45 pairs), **I-HAZE** (30 pairs), **NH-HAZE** (55 pairs), **Dense-Haze** (55 pairs): resized to 1024 px long edge via `cv2.INTER_AREA`.
3. **Run Experiments (E1–E13 & P2):**
   ```bash
   python src/exp_p0_e1_e2_e3_fast.py
   python src/exp_p0_e6_e5dcp.py
   python src/exp_e5_e10.py
   python src/exp_ldw_final_eval.py
   python src/exp_e6_ldw_stats.py
   python src/exp_e7_v2_clean.py
   python src/exp_p1_suite.py
   python src/exp_final_polish.py
   ```
   All summary and per-image CSV tables are already archived in `results/tables/`.

---

## Citation

```bibtex
@article{fu2026ldwdcp,
  author  = {Haoxiang Fu},
  title   = {Single-image dehazing via linear-space dual-weight transmission correction and failure analysis of the dark channel prior},
  journal = {Journal of Electronic Imaging},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
