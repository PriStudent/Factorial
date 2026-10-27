"""度量工具（NumPy 参考实现，本环境已测试）。

框格式约定：xyxy，单位为原图像素。

- iou / nwd：与 mmdet-aitod 的公式保持一致
  （third_party/mmdet-aitod/mmdet-nwdrka/mmdet/core/bbox/iou_calculators/metric_calculator.py，
   mode='nwd'，weight=2，constant=12.7）。
- iou_budget：提案命题 4 的误差预算。
- localization_errors：中心误差与尺度误差，用于 E8。
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) -> (N,M)"""
    a = np.asarray(a, float)[:, None, :]
    b = np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-12)


def pairwise_nwd(a: np.ndarray, b: np.ndarray, constant: float = 12.7, weight: float = 2.0,
                 eps: float = 1e-6) -> np.ndarray:
    """归一化 Wasserstein 距离（相似度，越大越近），逐项对应 mmdet-aitod 的 mode='nwd' 分支。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    c1 = (a[:, None, :2] + a[:, None, 2:]) / 2
    c2 = (b[None, :, :2] + b[None, :, 2:]) / 2
    d = c1 - c2
    center = d[..., 0] ** 2 + d[..., 1] ** 2 + eps
    w1 = a[:, None, 2] - a[:, None, 0] + eps
    h1 = a[:, None, 3] - a[:, None, 1] + eps
    w2 = b[None, :, 2] - b[None, :, 0] + eps
    h2 = b[None, :, 3] - b[None, :, 1] + eps
    wh = ((w1 - w2) ** 2 + (h1 - h2) ** 2) / weight ** 2
    return np.exp(-np.sqrt(center + wh) / constant)


# ---------------- 命题 4：IoU 误差预算 ----------------

def max_shift_for_iou(w: float | np.ndarray, t: float) -> np.ndarray:
    """边长 w 的正方形框，仅沿一个轴平移 δ 时 IoU=(w-δ)/(w+δ)。返回 IoU>=t 的最大 δ。"""
    w = np.asarray(w, float)
    return w * (1 - t) / (1 + t)


def scale_bounds_for_iou(t: float) -> tuple[float, float]:
    """同心缩放 (1+ε)：放大时 IoU=(1+ε)^-2，缩小时 IoU=(1+ε)^2。返回 IoU>=t 的 ε 区间。"""
    return float(np.sqrt(t) - 1), float(1 / np.sqrt(t) - 1)


def hit_probability(w: float | np.ndarray, t: float, sigma_x: float | np.ndarray) -> np.ndarray:
    """单轴偏移 δ~N(0, σ_x²) 时 P(|δ| <= δ_max)，把定位标准差换算成命中概率（命题 1 与 4 的连接）。"""
    dmax = max_shift_for_iou(w, t)
    sigma_x = np.maximum(np.asarray(sigma_x, float), 1e-12)
    return 2 * ndtr(dmax / sigma_x) - 1


# ---------------- E8：定位误差分解 ----------------

def localization_errors(pred: np.ndarray, gt: np.ndarray) -> dict[str, np.ndarray]:
    """已配对的预测框与 GT（逐行对应），返回中心误差（像素）与相对尺度误差。"""
    pred = np.asarray(pred, float)
    gt = np.asarray(gt, float)
    pc = (pred[:, :2] + pred[:, 2:]) / 2
    gc = (gt[:, :2] + gt[:, 2:]) / 2
    pw, ph = pred[:, 2] - pred[:, 0], pred[:, 3] - pred[:, 1]
    gw, gh = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    return {
        "center_err_px": np.linalg.norm(pc - gc, axis=1),
        "scale_err_w": pw / gw - 1,
        "scale_err_h": ph / gh - 1,
        "gt_size": np.sqrt(gw * gh),
    }


AITOD_AREA_RANGES = {
    # 与 Dome-DETR 的 src/data/dataset/coco_eval_aitod_faster.py 中 areaRng 一致
    "verytiny": (0 ** 2, 8 ** 2),
    "tiny": (8 ** 2, 16 ** 2),
    "small": (16 ** 2, 32 ** 2),
    "medium": (32 ** 2, 1e5 ** 2),
}
