"""合成亚像素基准（实验 E1 与单元测试用）。

刻意不复用 psf.render 的解析公式：这里在 8 倍超采样网格上画框、做高斯模糊、再块平均降采样，
用一条独立的数值路径生成图像，这样“解析渲染是否正确”可以被真正检验，而不是自己验证自己。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def make_scene(h: int = 128, w: int = 128, n_obj: int = 12, size_range=(4.0, 14.0),
               psf_sigma: float = 0.8, contrast=(20.0, 60.0), noise_sigma: float = 2.0,
               bg_level: float = 100.0, bg_gradient: float = 0.05, clutter: float = 0.0,
               ss: int = 8, seed: int = 0):
    """返回 (img, boxes_xyxy, polarity)。

    clutter > 0 时叠加平滑随机纹理（模拟背景杂波），幅度为 clutter。
    框坐标为连续的亚像素值，像素 (i, j) 覆盖 [j, j+1)×[i, i+1)。
    """
    rng = np.random.default_rng(seed)
    H, W = h * ss, w * ss
    hi = np.zeros((H, W))
    boxes, pols = [], []
    margin = size_range[1] + 4
    tries = 0
    while len(boxes) < n_obj and tries < 2000:
        tries += 1
        bw, bh = rng.uniform(*size_range, size=2)
        x1 = rng.uniform(margin, w - margin - bw)
        y1 = rng.uniform(margin, h - margin - bh)
        b = np.array([x1, y1, x1 + bw, y1 + bh])
        if any(_overlap_gap(b, o) < 3 for o in boxes):
            continue
        pol = rng.choice([1.0, -1.0])
        amp = pol * rng.uniform(*contrast)
        X1, Y1, X2, Y2 = (b * ss)
        # 超采样网格上按面积覆盖率画框（处理亚超采样像素的边）
        xs = np.arange(W)
        ys = np.arange(H)
        cx = np.clip(np.minimum(xs + 1, X2) - np.maximum(xs, X1), 0, 1)
        cy = np.clip(np.minimum(ys + 1, Y2) - np.maximum(ys, Y1), 0, 1)
        hi += amp * np.outer(cy, cx)
        boxes.append(b)
        pols.append(pol)
    hi = ndi.gaussian_filter(hi, psf_sigma * ss, mode="constant") if psf_sigma > 0 else hi
    img = hi.reshape(h, ss, w, ss).mean(axis=(1, 3))
    yy, xx = np.mgrid[0:h, 0:w]
    img += bg_level + bg_gradient * (xx - w / 2) + 0.5 * bg_gradient * (yy - h / 2)
    if clutter > 0:
        tex = ndi.gaussian_filter(rng.normal(size=(h, w)), 1.5)
        img += clutter * tex / (tex.std() + 1e-12)
    img += rng.normal(0, noise_sigma, size=(h, w))
    return img, np.array(boxes), np.array(pols)


def _overlap_gap(a, b):
    dx = max(b[0] - a[2], a[0] - b[2])
    dy = max(b[1] - a[3], a[1] - b[3])
    return max(dx, dy)
