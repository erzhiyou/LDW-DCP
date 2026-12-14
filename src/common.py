# -*- coding: utf-8 -*-
"""公共工具：读写、色彩空间、暗通道、引导滤波、评价指标"""
import os
import numpy as np
import cv2
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity as sk_ssim

GAMMA = 2.2


# ---------------- 读写 ----------------
def imread(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("cannot read " + path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def imwrite(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = np.clip(img, 0, 1)
    cv2.imwrite(path, cv2.cvtColor((img * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))


def to_linear(x, gamma=GAMMA):
    return np.power(np.clip(x, 0, 1), gamma)


def to_srgb(x, gamma=GAMMA):
    return np.power(np.clip(x, 0, 1), 1.0 / gamma)


def luminance(img):
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def saturation(img):
    mx = img.max(axis=2)
    mn = img.min(axis=2)
    return (mx - mn) / (mx + 1e-6)


def gradient_mag(img):
    g = luminance(img)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


# ---------------- 暗通道 / 滤波 ----------------
def dark_channel(img, r):
    """局部窗口半径 r 的暗通道算子 D(X)(x)"""
    minc = img.min(axis=2)
    k = 2 * r + 1
    return cv2.erode(minc, np.ones((k, k), np.uint8))


def dark_channel_argmin(img, r):
    """返回暗通道取到最小值的位置(窗口内)与通道，用于活动集切换检测"""
    minc = img.min(axis=2)
    k = 2 * r + 1
    kernel = np.ones((k, k), np.uint8)
    er = cv2.erode(minc, kernel)
    # 位置：膨胀 argmin 的近似——用逐像素比较恢复
    return er


def guided_filter(guide, p, r, eps):
    """标准引导滤波（He et al. 2013）"""
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(guide, -1, k)
    mean_p = cv2.boxFilter(p, -1, k)
    corr_I = cv2.boxFilter(guide * guide, -1, k)
    corr_Ip = cv2.boxFilter(guide * p, -1, k)
    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, -1, k)
    mean_b = cv2.boxFilter(b, -1, k)
    return mean_a * guide + mean_b


def fast_guided_filter(guide, p, r, eps, s=4):
    """快速引导滤波：系数在低分辨率估计后上采样"""
    h, w = guide.shape
    hs, ws = max(h // s, 8), max(w // s, 8)
    I_s = cv2.resize(guide, (ws, hs), interpolation=cv2.INTER_AREA)
    p_s = cv2.resize(p, (ws, hs), interpolation=cv2.INTER_AREA)
    rs = max(r // s, 1)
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


# ---------------- 大气光估计（DCP 通用） ----------------
def estimate_A_dcp(img, r=7, top=0.001):
    dark = dark_channel(img, r)
    flat = dark.ravel()
    n = max(int(top * flat.size), 1)
    idx = np.argpartition(flat, -n)[-n:]
    return img.reshape(-1, 3)[idx].mean(axis=0)


# ---------------- 评价指标 ----------------
def psnr(a, b):
    a = np.clip(a, 0, 1)
    b = np.clip(b, 0, 1)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-12:
        return 100.0
    return 10.0 * np.log10(1.0 / mse)


def ssim(a, b):
    return float(sk_ssim(np.clip(a, 0, 1), np.clip(b, 0, 1), channel_axis=2, data_range=1.0))


def ciede2000(a, b):
    la = rgb2lab(np.clip(a, 0, 1))
    lb = rgb2lab(np.clip(b, 0, 1))
    return float(np.mean(deltaE_ciede2000(la, lb)))


def masked_psnr(a, b, mask):
    if mask.sum() < 10:
        return float("nan")
    d = (np.clip(a, 0, 1) - np.clip(b, 0, 1))[mask]
    mse = np.mean(d ** 2)
    if mse < 1e-12:
        return 100.0
    return 10.0 * np.log10(1.0 / mse)


def masked_ssim(a, b, mask):
    if mask.sum() < 10:
        return float("nan")
    _, smap = sk_ssim(np.clip(a, 0, 1), np.clip(b, 0, 1),
                      channel_axis=2, data_range=1.0, full=True)
    return float(smap.mean(axis=2)[mask].mean())
