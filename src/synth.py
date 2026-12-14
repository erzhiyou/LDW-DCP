# -*- coding: utf-8 -*-
"""合成雾数据集生成器

构造带精确深度图与区域掩膜的合成场景（天空 / 地面 / 近景高反照率白物 / 人工光源），
再按 Koschmieder 大气散射模型合成有雾图像：
    I(x) = J(x)·t(x) + A·(1-t(x)),  t(x) = exp(-β·d(x))
输出为 sRGB 编码 8bit 图像，与真实相机成像一致（方法需自行线性化）。

生成内容：
    clean/      无雾真值 J
    hazy/       有雾观测 I
    depth/      深度图（米）
    masks/      sky / white / light 三类区域掩膜（png, 0/255）
    meta.json   每张图的 A、β、场景参数
"""
import os
import json
import numpy as np
import cv2
from common import imwrite, to_srgb

D_NEAR = 2.0      # 最近处深度（米）
D_FAR = 45.0      # 地平线处深度（米）
D_SKY = 400.0     # 天空等效深度（米），t→0


def _lowfreq(rng, h, w, scale):
    small = rng.random((max(h // scale, 2), max(w // scale, 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def make_scene(rng, H=240, W=320):
    """返回 J(线性辐射, 0-1), depth, mask_sky, mask_white, mask_light"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    horizon = int(H * rng.uniform(0.36, 0.52))

    # ---- 天空：竖直渐变 + 低频云 ----
    top = np.array([rng.uniform(0.28, 0.45), rng.uniform(0.48, 0.62), rng.uniform(0.76, 0.92)])
    bot = np.clip(top * 1.10 + rng.uniform(0.05, 0.15), 0, 1)
    ts = np.clip(yy / max(horizon, 1), 0, 1)[..., None]
    sky = top * (1 - ts) + bot * ts
    cloud = np.clip((_lowfreq(rng, H, W, 28) - 0.45) * 2.4, 0, 1)
    sky = sky + cloud[..., None] * rng.uniform(0.04, 0.16)
    J = np.clip(sky, 0, 1)

    depth = np.full((H, W), D_SKY, np.float32)
    mask_sky = np.ones((H, W), bool)
    mask_white = np.zeros((H, W), bool)
    mask_light = np.zeros((H, W), bool)

    # ---- 地面：透视纹理 ----
    u = np.clip((yy - horizon) / max(H - horizon, 1), 0, 1)
    d_ground = D_NEAR + (D_FAR - D_NEAR) * np.power(1 - u, 1.6)
    tex = rng.random((512, 512)).astype(np.float32)
    tex = 0.5 * cv2.GaussianBlur(tex, (0, 0), 1.2) + 0.5 * cv2.GaussianBlur(tex, (0, 0), 6.0)
    tex = (tex - tex.min()) / (tex.max() - tex.min() + 1e-6)
    persp = 0.12 + 0.88 * u
    map_x = ((xx - W / 2) / persp * 0.55 + 256).astype(np.float32)
    map_y = (1.0 / persp * 30.0 + 256).astype(np.float32)
    gtex = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    base = np.array([rng.uniform(0.18, 0.42), rng.uniform(0.20, 0.42), rng.uniform(0.14, 0.36)])
    ground = base[None, None, :] * (0.45 + 1.1 * gtex[..., None])
    ground = np.clip(ground, 0, 1)

    g = yy >= horizon
    J[g] = ground[g]
    depth[g] = d_ground[g]
    mask_sky[g] = False

    # ---- 物体：若干矩形/椭圆，部分为近景高反照率白物 ----
    n_obj = int(rng.integers(4, 10))
    for _ in range(n_obj):
        d_obj = float(rng.uniform(D_NEAR * 1.3, D_FAR * 0.55))
        u_obj = 1.0 - ((d_obj - D_NEAR) / (D_FAR - D_NEAR)) ** (1 / 1.6)
        y_base = int(horizon + u_obj * (H - horizon))
        h_obj = int(np.clip(H * rng.uniform(0.5, 1.6) / d_obj * 2.0, 10, H * 0.42))
        w_obj = int(np.clip(h_obj * rng.uniform(0.5, 1.8), 10, W * 0.40))
        cx = int(rng.uniform(w_obj // 2 + 2, W - w_obj // 2 - 2))
        y0, y1 = max(y_base - h_obj, 0), min(y_base, H)
        x0, x1 = max(cx - w_obj // 2, 0), min(cx + w_obj // 2, W)
        if y1 - y0 < 6 or x1 - x0 < 6:
            continue
        is_white = rng.random() < 0.45
        if is_white:
            alb = rng.uniform(0.80, 0.97)
            col = np.array([alb, alb, alb]) + rng.uniform(-0.03, 0.03, 3)
        else:
            col = rng.uniform(0.08, 0.75, 3)
        ph, pw = y1 - y0, x1 - x0
        shade = 0.86 + 0.28 * _lowfreq(rng, ph, pw, 5)
        patch = col[None, None, :] * shade[..., None]
        kind = rng.random()
        if kind < 0.35:                      # 窗格/条纹纹理，制造边缘
            step_y = max(ph // int(rng.integers(2, 5)), 3)
            step_x = max(pw // int(rng.integers(2, 5)), 3)
            grid = np.ones((ph, pw), np.float32)
            grid[::step_y, :] *= 0.55
            grid[:, ::step_x] *= 0.62
            patch = patch * grid[..., None]
        elif kind < 0.55:                    # 椭圆（车身/圆形物体）
            cyy, cxx = np.mgrid[0:ph, 0:pw].astype(np.float32)
            inside = (((cyy - ph / 2) / (ph / 2)) ** 2 + ((cxx - pw / 2) / (pw / 2)) ** 2) <= 1.0
            patch = np.where(inside[..., None], patch, J[y0:y1, x0:x1])
        patch = np.clip(patch, 0, 1)
        sel = np.ones((ph, pw), bool) if kind >= 0.55 or kind < 0.35 else inside
        J[y0:y1, x0:x1][sel] = patch[sel]
        depth[y0:y1, x0:x1][sel] = d_obj
        mask_sky[y0:y1, x0:x1][sel] = False
        if is_white:
            mask_white[y0:y1, x0:x1][sel] = True

    # ---- 斑马线：近处高反照率条纹（带边缘，典型白物误判源） ----
    if rng.random() < 0.6:
        y_c = int(horizon + (H - horizon) * rng.uniform(0.45, 0.85))
        band = int(rng.uniform(10, 20))
        n_str = int(rng.integers(4, 8))
        w_str = max(W // (n_str * 2), 6)
        for k in range(n_str):
            xa = int(W * (k * 2 + 0.5) / (n_str * 2))
            xb = min(xa + w_str, W)
            ya, yb = max(y_c, horizon), min(y_c + band, H)
            if yb - ya < 3:
                continue
            J[ya:yb, xa:xb] = rng.uniform(0.82, 0.95)
            depth[ya:yb, xa:xb] = depth[ya:yb, xa:xb]
            mask_white[ya:yb, xa:xb] = True
            mask_sky[ya:yb, xa:xb] = False

    # ---- 人工光源：亮斑 + 光晕（近景高亮，t 较大） ----
    if rng.random() < 0.55:
        d_l = float(rng.uniform(D_NEAR * 2.0, D_FAR * 0.35))
        u_l = 1.0 - ((d_l - D_NEAR) / (D_FAR - D_NEAR)) ** (1 / 1.6)
        yl = int(np.clip(horizon + u_l * (H - horizon) - rng.uniform(20, 60), 8, H - 8))
        xl = int(rng.uniform(20, W - 20))
        rad = float(rng.uniform(3.0, 6.0))
        dist = np.sqrt((yy - yl) ** 2 + (xx - xl) ** 2)
        core = np.exp(-(dist / rad) ** 2)
        halo = 0.45 * np.exp(-(dist / (rad * 4.5)) ** 2)
        lamp = np.clip(core + halo, 0, 1)
        J = np.clip(J * (1 - lamp[..., None]) + lamp[..., None] * np.array([1.0, 0.95, 0.80]), 0, 1)
        depth[lamp > 0.35] = d_l
        mask_light[lamp > 0.35] = True
        mask_sky[lamp > 0.35] = False

    return J.astype(np.float32), depth.astype(np.float32), mask_sky, mask_white, mask_light


def add_haze(J, depth, A, beta, rng=None, noise=0.004, beta_map=None):
    t = np.exp(-beta * depth) if beta_map is None else np.exp(-beta_map * depth)
    I = J * t[..., None] + A[None, None, :] * (1 - t[..., None])
    if rng is not None and noise > 0:
        I = I + rng.normal(0, noise, I.shape).astype(np.float32)
    return np.clip(I, 0, 1), t.astype(np.float32)


def build(out_dir, n, seed, prefix="", nonuniform=False):
    rng = np.random.default_rng(seed)
    H, W = 240, 320
    for sub in ("clean", "hazy", "depth", "masks/sky", "masks/white", "masks/light"):
        os.makedirs(os.path.join(out_dir, *sub.split("/")), exist_ok=True)
    meta = []
    for i in range(n):
        J, depth, m_sky, m_white, m_light = make_scene(rng, H, W)
        A = (0.80 + 0.20 * rng.random(3)).astype(np.float32)
        beta = float(rng.uniform(0.020, 0.070))
        bmap = None
        if nonuniform:
            bmap = beta * (0.55 + 0.9 * _lowfreq(rng, H, W, 40)).astype(np.float32)
        I, t = add_haze(J, depth, A, beta, rng=rng, beta_map=bmap)

        name = f"{prefix}{i:04d}"
        imwrite(os.path.join(out_dir, "clean", name + ".png"), to_srgb(J))
        imwrite(os.path.join(out_dir, "hazy", name + ".png"), to_srgb(I))
        cv2.imwrite(os.path.join(out_dir, "depth", name + ".png"),
                    (np.clip(depth / D_SKY, 0, 1) * 255).astype(np.uint8))
        for nm, m in (("sky", m_sky), ("white", m_white), ("light", m_light)):
            cv2.imwrite(os.path.join(out_dir, "masks", nm, name + ".png"),
                        (m.astype(np.uint8) * 255))
        meta.append({"name": name, "A": [float(x) for x in A], "beta": beta,
                     "nonuniform": bool(nonuniform),
                     "t_min": float(t.min()), "t_max": float(t.max()),
                     "sky_ratio": float(m_sky.mean()),
                     "white_ratio": float(m_white.mean()),
                     "light_ratio": float(m_light.mean())})
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = os.path.join(root, "data")
    for sub in ("val", "test", "test_nonuniform"):
        os.makedirs(os.path.join(data, sub), exist_ok=True)
    m1 = build(os.path.join(data, "val"), 80, seed=1, prefix="v")
    m2 = build(os.path.join(data, "test"), 200, seed=2, prefix="t")
    m3 = build(os.path.join(data, "test_nonuniform"), 120, seed=3, prefix="n", nonuniform=True)
    print("val", len(m1), "test", len(m2), "test_nonuniform", len(m3))
    print("test 平均天空占比 %.3f 白物占比 %.3f 光源占比 %.3f" % (
        np.mean([m["sky_ratio"] for m in m2]),
        np.mean([m["white_ratio"] for m in m2]),
        np.mean([m["light_ratio"] for m in m2])))
