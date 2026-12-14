# -*- coding: utf-8 -*-
"""本文方法 ARP-DCP：主动辐射微扰响应 + 暗通道先验（单尺度为主，多尺度 Q_S 为可选诊断扩展）

流程（对应论文 3.1-3.5）：
  1. 线性辐射空间预处理
  2. 高亮低梯度候选区域 + 辐射一致性代价稳健统计 -> 候选大气光 A*
  3. 主动薄雾微扰 t_p=0.85 -> 暗通道有限差分响应 S_k（可选多尺度计算 V_S、Q_S、P_sw）
  4. 分别构造近景高亮保护权重 alpha_w 与天空修正权重 alpha_s
  5. 快速引导滤波保边细化 + 大气散射模型重建
"""
import time
import numpy as np
import cv2

from common import (to_linear, to_srgb, luminance, saturation, gradient_mag,
                    dark_channel, fast_guided_filter, sigmoid, estimate_A_dcp)

DEFAULT = dict(
    omega=0.95, r=7, t0=0.1, eps=1e-3, gf_r=16,
    tp_list=(0.85,),
    cand_L=0.95, cand_G=0.20, lam_d=0.5, tp_est=0.85, a_iters=5,
    tau_D=0.85, s_D=0.04, tau_L=0.80, s_L=0.08, tau_G=0.06, s_G=0.02, tau_S=0.30,
    tau_Dw=0.70, s_Dw=0.05, tau_Lw=0.70, s_Lw=0.10,
    tau_Sat=0.25, s_Sat=0.05, tau_Sw=0.12,
    tau_sky=0.30, eta=1000.0, sw_thr=0.05,
    use_robust_A=True, use_alpha_w=True, use_alpha_s=True, use_Q=False,
    profile=False,
)


# ---------------------------------------------------------------- 大气光
def estimate_A_robust(Ilin, r, tp=0.85, lam=0.5, qL=0.95, qG=0.20, iters=5, A_init=None):
    """候选区域 + 辐射一致性代价的稳健候选估计（对应论文式(4)）"""
    L = luminance(Ilin)
    G = gradient_mag(Ilin)
    cand = (L >= np.quantile(L, qL)) & (G <= np.quantile(G, qG))
    if cand.sum() < 20:
        cand = L >= np.quantile(L, 0.90)
    px = Ilin[cand]
    D0 = dark_channel(Ilin, r)
    A = np.median(px, axis=0) if A_init is None else np.asarray(A_init, np.float32)
    for _ in range(iters):
        Ipert = Ilin * tp + A[None, None, :] * (1 - tp)
        drift = np.abs(Ipert - Ilin).mean(axis=2)
        dcost = np.abs(dark_channel(Ipert, r) - D0)
        cost = (drift + lam * dcost)[cand]
        keep = cost <= np.quantile(cost, 0.5)
        if keep.sum() < 10:
            break
        A = np.median(px[keep], axis=0)
    return np.clip(A, 0.05, 1.0), cand


# ---------------------------------------------------------------- 微扰响应
def perturbation_response(Ilin, A, r, tp_list, eta=DEFAULT["eta"], sw_thr=DEFAULT["sw_thr"]):
    """多尺度暗通道有限差分响应与活动集切换检测"""
    D0 = dark_channel(Ilin, r)
    # 暗通道由哪个颜色通道取得（窗口最小值对通道可交换）
    er = np.stack([cv2.erode(Ilin[..., c], np.ones((2 * r + 1, 2 * r + 1), np.uint8))
                   for c in range(3)], axis=2)
    cstar = np.argmin(er, axis=2)
    A_ch = A[cstar]

    minA = max(float(np.min(A)), 1e-3)
    S, R = [], []
    for tp in tp_list:
        Ipert = Ilin * tp + A[None, None, :] * (1 - tp)
        Dk = dark_channel(Ipert, r)
        denom = max(1.0 - tp, 1e-6) * minA
        S.append((Dk - D0) / denom)
        # 活动集不变时的线性预测
        pred = (1 - tp) * (A_ch - D0)
        R.append(np.abs((Dk - D0) - pred) / denom)
    S = np.stack(S, axis=0)
    R = np.stack(R, axis=0)
    Sbar = S.mean(axis=0)
    V_S = S.var(axis=0)
    Q_S = np.exp(-eta * V_S)
    P_sw = (R > sw_thr).mean(axis=0)
    return dict(D0=D0, S=S, Sbar=Sbar, V_S=V_S, Q_S=Q_S, P_sw=P_sw, cstar=cstar)


# ---------------------------------------------------------------- 主流程
def arp_dcp(img, P=None, debug=False):
    p = dict(DEFAULT)
    if P:
        p.update(P)
    prof = p["profile"]
    st = {}
    t_s = time.perf_counter() if prof else 0.0
    Ilin = to_linear(img)
    if prof:
        st["linear"] = time.perf_counter() - t_s
        t_s = time.perf_counter()

    # 2. 候选大气光
    if p["use_robust_A"]:
        A, cand = estimate_A_robust(Ilin, p["r"], tp=p["tp_est"], lam=p["lam_d"],
                                    qL=p["cand_L"], qG=p["cand_G"], iters=p["a_iters"])
    else:
        A, cand = np.clip(estimate_A_dcp(Ilin, p["r"]), 0.05, 1.0), None
    if prof:
        st["airlight"] = time.perf_counter() - t_s
        t_s = time.perf_counter()

    # 3. 微扰响应
    resp = perturbation_response(Ilin, A, p["r"], p["tp_list"],
                                 eta=p["eta"], sw_thr=p["sw_thr"])
    Dn = dark_channel(Ilin / A[None, None, :], p["r"])
    Q = resp["Q_S"] if p["use_Q"] else np.ones_like(Dn)
    if prof:
        st["response"] = time.perf_counter() - t_s
        t_s = time.perf_counter()

    # 4. 权重
    LA = float(luminance(A[None, None, :])[0, 0])
    Ln = np.clip(luminance(Ilin) / max(LA, 1e-3), 0, 1.6)
    Sat = saturation(Ilin)
    G = gradient_mag(Ilin)
    Sbar = resp["Sbar"]

    c_s = (sigmoid((Dn - p["tau_D"]) / p["s_D"])
           * sigmoid((Ln - p["tau_L"]) / p["s_L"])
           * sigmoid((p["tau_G"] - G) / p["s_G"])
           * np.exp(-(Sbar / p["tau_S"]) ** 2) * Q)
    c_w = (sigmoid((Dn - p["tau_Dw"]) / p["s_Dw"])
           * sigmoid((Ln - p["tau_Lw"]) / p["s_Lw"])
           * sigmoid((p["tau_Sat"] - Sat) / p["s_Sat"])
           * (1.0 - np.exp(-(Sbar / p["tau_Sw"]) ** 2)) * Q)

    guide = luminance(Ilin)
    a_s = np.clip(fast_guided_filter(guide, c_s, p["gf_r"], p["eps"]), 0, 1)
    a_w = np.clip(fast_guided_filter(guide, c_w, p["gf_r"], p["eps"]), 0, 1) * (1 - a_s)
    if not p["use_alpha_s"]:
        a_s = np.zeros_like(a_s)
    if not p["use_alpha_w"]:
        a_w = np.zeros_like(a_w)
    if prof:
        st["weights"] = time.perf_counter() - t_s
        t_s = time.perf_counter()

    # 5. 透射率与重建
    t_w = 1.0 - p["omega"] * (1 - a_w) * Dn
    t = (1 - a_s) * t_w + a_s * np.maximum(t_w, p["tau_sky"])
    t = np.clip(t, 0.01, 1.0)
    t_ref = np.clip(fast_guided_filter(guide, t, p["gf_r"], p["eps"]), 0.0, 1.0)
    J = (Ilin - A[None, None, :]) / np.maximum(t_ref, p["t0"])[..., None] + A[None, None, :]
    out = to_srgb(np.clip(J, 0, 1))
    if prof:
        st["reconstruct"] = time.perf_counter() - t_s

    info = dict(A=A, t=t_ref, Dn=Dn, alpha_s=a_s, alpha_w=a_w, cand=cand)
    if prof:
        info["stage_time"] = st
    if debug:
        info.update(resp)
    return out, info
