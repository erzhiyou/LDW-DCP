# -*- coding: utf-8 -*-
"""在 CPU 上评测轻量级深度学习基线 AOD-Net（Li et al., ICCV 2017）

使用官方开源预训练权重（weights/aodnet_dehazer.pth），仅做 CPU 推理，
在完全相同的分辨率与指标协议下评测 5 个公开基准与自建合成集。
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import time
import csv
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import imread, psnr, ssim, ciede2000, masked_psnr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WPATH = os.path.join(ROOT, "weights", "aodnet_dehazer.pth")


class AODNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, 3, 1, 1, 0, bias=True)
        self.e_conv2 = nn.Conv2d(3, 3, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(6, 3, 5, 1, 2, bias=True)
        self.e_conv4 = nn.Conv2d(6, 3, 7, 1, 3, bias=True)
        self.e_conv5 = nn.Conv2d(12, 3, 3, 1, 1, bias=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(torch.cat((x1, x2), 1)))
        x4 = self.relu(self.e_conv4(torch.cat((x2, x3), 1)))
        x5 = self.relu(self.e_conv5(torch.cat((x1, x2, x3, x4), 1)))
        return self.relu((x5 * x) - x5 + 1.0)


def load_aodnet():
    m = AODNet()
    m.load_state_dict(torch.load(WPATH, map_location="cpu", weights_only=True))
    m.eval()
    return m


def infer_aodnet(model, img):
    with torch.no_grad():
        inp = torch.from_numpy(img.transpose(2, 0, 1))[None].float()
        out = model(inp)[0].numpy().transpose(1, 2, 0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def eval_public(model):
    tags = ["SOTS_outdoor", "OHAZE", "IHAZE", "NHHAZE", "DenseHaze"]
    summ_rows = []
    for tag in tags:
        d = os.path.join(ROOT, "data", "public", tag)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        rows = []
        for i, m in enumerate(meta):
            nm = m["name"]
            hazy = imread(os.path.join(d, "hazy", nm + ".png"))
            clean = imread(os.path.join(d, "clean", nm + ".png"))
            t0 = time.time()
            out = infer_aodnet(model, hazy)
            dt = time.time() - t0
            rows.append(dict(
                dataset=tag, image=nm, method="AOD-Net",
                psnr=psnr(out, clean), ssim=ssim(out, clean),
                de2000=ciede2000(out, clean), time=dt,
            ))
        summ = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "de2000", "time")}
        summ_rows.append(dict(dataset=tag, n_pairs=len(meta), method="AOD-Net", **summ))
        print("[Public] %-14s (%3d) PSNR=%.3f  SSIM=%.4f  dE=%.3f  time=%.3fs" % (
            tag, len(meta), summ["psnr"], summ["ssim"], summ["de2000"], summ["time"]))
        with open(os.path.join(ROOT, "results", "tables", "aodnet_public_%s.csv" % tag),
                  "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(ROOT, "results", "tables", "aodnet_public_summary.csv"),
              "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ_rows[0].keys()))
        w.writeheader()
        w.writerows(summ_rows)


def eval_synthetic(model):
    summ_rows = []
    for split in ("test", "test_nonuniform"):
        d = os.path.join(ROOT, "data", split)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        rows = []
        for m in meta:
            nm = m["name"]
            hazy = imread(os.path.join(d, "hazy", nm + ".png"))
            clean = imread(os.path.join(d, "clean", nm + ".png"))
            masks = {k: imread(os.path.join(d, "masks", k, nm + ".png"))[..., 0] > 0.5
                     for k in ("sky", "white", "light")}
            t0 = time.time()
            out = infer_aodnet(model, hazy)
            dt = time.time() - t0
            rows.append(dict(
                split=split, image=nm, method="AOD-Net",
                psnr=psnr(out, clean), ssim=ssim(out, clean), de2000=ciede2000(out, clean),
                psnr_sky=masked_psnr(out, clean, masks["sky"]),
                psnr_white=masked_psnr(out, clean, masks["white"]),
                psnr_light=masked_psnr(out, clean, masks["light"]),
                time=dt,
            ))
        keys = ("psnr", "ssim", "de2000", "psnr_sky", "psnr_white", "psnr_light", "time")
        summ = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
        summ_rows.append(dict(split=split, n_pairs=len(meta), method="AOD-Net", **summ))
        print("[Synth]  %-14s (%3d) PSNR=%.3f  SSIM=%.4f  dE=%.3f  white=%.3f  light=%.3f  time=%.3fs" % (
            split, len(meta), summ["psnr"], summ["ssim"], summ["de2000"],
            summ["psnr_white"], summ["psnr_light"], summ["time"]))
    with open(os.path.join(ROOT, "results", "tables", "aodnet_synthetic_summary.csv"),
              "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ_rows[0].keys()))
        w.writeheader()
        w.writerows(summ_rows)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    model = load_aodnet()
    eval_synthetic(model)
    eval_public(model)
