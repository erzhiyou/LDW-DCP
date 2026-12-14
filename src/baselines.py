# -*- coding: utf-8 -*-
"""对比方法：DCP / CAP / Haze-Lines / BCCR

说明：四个 baseline 均为按原论文算法流程自行实现的 Python 版本
（BCCR 为保持 CPU 可行的简化实现，见 bccr() 内注释），非官方 MATLAB 代码。
"""
import numpy as np
import cv2
from scipy.spatial import cKDTree

from common import (dark_channel, guided_filter, luminance, estimate_A_dcp)


def _recover(I, A, t, t0=0.1):
    t = np.maximum(t, t0)[..., None]
    return np.clip((I - A[None, None, :]) / t + A[None, None, :], 0, 1)


# ---------------------------------------------------------------- DCP
def dcp(img, omega=0.95, r=7, eps=1e-3, t0=0.1):
    """He et al. 2011 暗通道先验 + 引导滤波"""
    A = estimate_A_dcp(img, r)
    t = 1.0 - omega * dark_channel(img / A[None, None, :], r)
    t_ref = guided_filter(luminance(img), t, 16, eps)
    return _recover(img, A, t_ref, t0), {"A": A, "t": t_ref}


# ---------------------------------------------------------------- CAP
def cap(img, r=7, eps=1e-3, t0=0.1, beta=1.0):
    """Zhu et al. 2015 颜色衰减先验（线性回归系数取原论文标定值）"""
    theta0, theta1, theta2 = 0.121779, 0.959710, -0.780245
    hsv = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    d = np.clip(theta0 + theta1 * v + theta2 * s, 0, 1)
    t = np.exp(-beta * d)
    A = estimate_A_dcp(img, r)
    t_ref = guided_filter(luminance(img), t, 16, eps)
    return _recover(img, A, t_ref, t0), {"A": A, "t": t_ref}


# ---------------------------------------------------------------- Haze-Lines
def hazelines(img, r=7, eps=1e-3, t0=0.1, K=8, n_sample=20000, seed=0):
    """Berman et al. 2016 非局部雾线去雾（Python 实现）"""
    h, w, _ = img.shape
    A = estimate_A_dcp(img, r)
    IA = img - A[None, None, :]                       # 以大气光为原点的坐标
    flat = IA.reshape(-1, 3)
    n = flat.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n_sample, n), replace=False)
    tree = cKDTree(flat[idx])
    _, nn = tree.query(flat, k=K)                     # 每像素的雾线近邻
    nb = flat[idx[nn]]                                # (n, K, 3)

    radius = np.linalg.norm(flat, axis=1)             # r(x) = ||I(x)-A||
    rmax = np.linalg.norm(nb, axis=2).max(axis=1)     # 雾线内最大半径
    t_est = radius / np.maximum(rmax, 1e-6)

    # 透射率下界：J<=1  =>  t >= 1 - min_y (I^c(y)-A^c)/(1-A^c)
    denom = np.maximum(1.0 - A, 1e-3)[None, None, :]
    lb = 1.0 - (nb / denom).min(axis=1)               # (n,3)
    t_lb = lb.max(axis=1)

    t = np.minimum(t_est, t_lb).reshape(h, w)
    t = np.clip(t, 0.01, 1.0)
    t_ref = guided_filter(luminance(img), t, 16, eps)
    return _recover(img, A, t_ref, t0), {"A": A, "t": t_ref}


# ---------------------------------------------------------------- BCCR
def bccr(img, omega=0.95, r=7, t0=0.1, lam=1.0, mu=0.05, iters=25, eps=1e-3):
    """Meng et al. 2013 边界约束与上下文正则化（简化实现）

    目标： min_t ||t-t_dcp||^2 + lam*||t-t_LB||^2 + mu*||W o grad t||_1
    其中 t_LB 由 J in [0,1] 导出：t >= max_c max((I^c-A^c)/(1-A^c), (A^c-I^c)/A^c)
    L1 上下文正则用 IRLS（权 W = 1/(|grad t|+eps)）加固定点迭代近似求解。
    """
    A = estimate_A_dcp(img, r)
    Dn = dark_channel(img / A[None, None, :], r)
    t_dcp = 1.0 - omega * Dn

    Ia = img - A[None, None, :]
    lb1 = Ia / np.maximum(1.0 - A[None, None, :], 1e-3)
    lb2 = -Ia / np.maximum(A[None, None, :], 1e-3)
    t_lb = np.maximum(lb1, lb2).max(axis=2)
    t_lb = np.clip(t_lb, 0.0, 1.0)

    t = np.clip(np.maximum(t_dcp, t_lb), 0.05, 1.0)
    for _ in range(iters):
        gx = np.roll(t, -1, axis=1) - t
        gy = np.roll(t, -1, axis=0) - t
        wx = 1.0 / (np.abs(gx) + 1e-3)
        wy = 1.0 / (np.abs(gy) + 1e-3)
        qx = wx * gx
        qy = wy * gy
        # 梯度的伴随算子（后向差分）
        div = (qx - np.roll(qx, 1, axis=1)) + (qy - np.roll(qy, 1, axis=0))
        t_new = (t_dcp + lam * t_lb + mu * div) / (1.0 + lam)
        t = np.clip(0.5 * t + 0.5 * t_new, 0.01, 1.0)

    t_ref = guided_filter(luminance(img), t, 16, eps)
    return _recover(img, A, t_ref, t0), {"A": A, "t": t_ref}
