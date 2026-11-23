"""H12 的窗口几何与残差编码（设计第 3 节）。只依赖 NumPy；torch 版本在 sampling.py。

坐标约定（项目技术约定）：像素 (i, j) 覆盖 [j, j+1)×[i, i+1)；COCO 结果文件的 bbox 为 xywh（原图像素）。
  - 作用对象：sqrt(w·h) < APPLY_BELOW（16 px）的预测。
  - 窗口：以预测中心为中心、边长 S = max(16, c·sqrt(w·h)) 的正方形，重采样到 OUT×OUT（64×64）；
    输出格点 (v, u) 的中心在原图连续坐标 (x0 + (u + 0.5)·S/OUT, y0 + (v + 0.5)·S/OUT)，x0 = cx − S/2。
  - 残差：t = ((gcx − pcx)/S, (gcy − pcy)/S, log(gw/pw), log(gh/ph))；解码前每项裁剪到 [−CLIP, CLIP]。
状态：tests/test_h12.py 覆盖（运行结果见该文件的运行记录）。
"""
from __future__ import annotations

import numpy as np

APPLY_BELOW = 16.0
MIN_WINDOW = 16.0
OUT = 64
CLIP = 0.5
EPS_WH = 1e-3


def side(wh):
    """xywh 数组（…×4）→ 边长 sqrt(w·h)。"""
    wh = np.asarray(wh, dtype=np.float64)
    return np.sqrt(np.maximum(wh[..., 2], 0) * np.maximum(wh[..., 3], 0))


def applies(xywh):
    """作用对象掩码：sqrt(w·h) < 16 px。"""
    return side(xywh) < APPLY_BELOW


def window_size(xywh, c):
    return np.maximum(MIN_WINDOW, c * side(xywh))


def centers(xywh):
    b = np.asarray(xywh, dtype=np.float64)
    return b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2


def window_grid(xywh, c, out=OUT):
    """返回每个窗口 OUT×OUT 个采样点的原图连续坐标 (xs, ys)，形状 (N, OUT)（x 沿 u，y 沿 v）。"""
    cx, cy = centers(xywh)
    S = window_size(xywh, c)
    t = (np.arange(out) + 0.5) / out - 0.5          # 相对窗口中心、以 S 为单位
    return cx[:, None] + t[None] * S[:, None], cy[:, None] + t[None] * S[:, None]


def encode(pred_xywh, gt_xywh, c):
    """训练目标：(dx/S, dy/S, dlog w, dlog h)。S 取自预测框。"""
    p, g = np.asarray(pred_xywh, np.float64), np.asarray(gt_xywh, np.float64)
    S = window_size(p, c)
    pcx, pcy = centers(p)
    gcx, gcy = centers(g)
    pw, ph = np.maximum(p[:, 2], EPS_WH), np.maximum(p[:, 3], EPS_WH)
    return np.stack([(gcx - pcx) / S, (gcy - pcy) / S, np.log(g[:, 2] / pw), np.log(g[:, 3] / ph)], axis=1)


def decode(pred_xywh, t, c, clip=CLIP):
    """网络输出 t（N×4）→ 新框 xywh。先裁剪到 [−clip, clip]。clip=None 时不裁剪（只用于往返测试）。"""
    p = np.asarray(pred_xywh, np.float64)
    t = np.asarray(t, np.float64)
    if clip is not None:
        t = np.clip(t, -clip, clip)
    S = window_size(p, c)
    pcx, pcy = centers(p)
    pw, ph = np.maximum(p[:, 2], EPS_WH), np.maximum(p[:, 3], EPS_WH)
    cx, cy = pcx + t[:, 0] * S, pcy + t[:, 1] * S
    w, h = pw * np.exp(t[:, 2]), ph * np.exp(t[:, 3])
    return np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)


def scalars(xywh, score):
    """标量输入（类别嵌入在网络里）：log w、log h（像素）、分数。"""
    b = np.asarray(xywh, np.float64)
    return np.stack([np.log(np.maximum(b[:, 2], EPS_WH)), np.log(np.maximum(b[:, 3], EPS_WH)),
                     np.asarray(score, np.float64)], axis=1).astype(np.float32)
