"""几何校准模块 GCM（NumPy 参考实现，本环境已测试）。

只用固定的、零均值的微分算子在图像上找“像小目标的斑点”，不使用任何语义特征。
对应提案方法 A 节与 D 节的噪声防护：

1. 多尺度尺度归一化 LoG 响应：R_σ = -σ² · LoG_σ(I)（亮目标为正）
2. 噪声自适应显著性：z = R_σ / (σ_n · σ² · ||LoG_σ||₂)，σ_n 由拉普拉斯残差的 MAD 估计
3. 尺度空间 3×3×3 非极大值抑制
4. Hessian 特征值比值剔除一维边缘（与 SIFT 的边缘剔除同理）
5. 中心-环带局部对比度检验
6. 亚像素精定位：x、y 方向各做一次三点抛物线拟合

说明：提案正文写的是“结构张量 λ_min”。这里用的是 Hessian 特征值比值，
因为对斑点检测而言它与 LoG 同源、更直接；两者的取舍留给预实验 E7 比较。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class GCMConfig:
    sigmas: tuple[float, ...] = (1.0, 1.4, 2.0, 2.8, 4.0)
    polarity: str = "both"          # 'bright' | 'dark' | 'both'
    z_thresh: float = 5.0           # 显著性阈值（以噪声标准差为单位）
    edge_ratio_max: float = 10.0    # Hessian: tr²/det 上限，越大越宽松
    contrast_thresh: float = 3.0    # 中心-环带对比度阈值（以环带离散度为单位）
    max_anchors: int = 3000


def estimate_noise_sigma(img: np.ndarray) -> float:
    """用 3×3 拉普拉斯残差的 MAD 估计白噪声标准差。

    核 [[1,-2,1],[-2,4,-2],[1,-2,1]] 的 L2 范数为 6，因此 σ_n ≈ 1.4826·MAD / 6。
    该核对常数和线性背景的响应为 0，所以缓变背景不会抬高噪声估计。
    """
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    r = ndi.convolve(img.astype(float), k, mode="reflect")
    mad = np.median(np.abs(r - np.median(r)))
    return float(1.4826 * mad / 6.0)


def _log_kernel_norm(sigma: float) -> float:
    """σ²·LoG_σ 作用于单位冲激的 L2 范数，用于把响应换算成噪声标准差单位。"""
    n = int(np.ceil(8 * sigma)) * 2 + 1
    delta = np.zeros((n, n))
    delta[n // 2, n // 2] = 1.0
    return float(np.linalg.norm(sigma ** 2 * ndi.gaussian_laplace(delta, sigma)))


def _parabola_offset(fm: float, f0: float, fp: float) -> float:
    den = fm - 2 * f0 + fp
    if abs(den) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (fm - fp) / den, -0.5, 0.5))


def detect_anchors(img: np.ndarray, cfg: GCMConfig = GCMConfig(),
                   noise_sigma: float | None = None) -> np.ndarray:
    """返回 (K, 6) 数组：x, y, sigma, z, contrast, polarity(+1 亮 / -1 暗)。

    坐标约定：像素 (row=i, col=j) 覆盖 [j, j+1)×[i, i+1)，像素中心为 (j+0.5, i+0.5)，
    与 COCO 的 xyxy 框坐标一致。
    """
    img = np.asarray(img, float)
    sn = estimate_noise_sigma(img) if noise_sigma is None else noise_sigma
    sn = max(sn, 1e-6)
    sig = np.asarray(cfg.sigmas, float)

    resp = np.stack([-(s ** 2) * ndi.gaussian_laplace(img, s) for s in sig])   # (S,H,W)
    noise = np.array([sn * _log_kernel_norm(s) for s in sig])[:, None, None]
    polarities = {"bright": (1,), "dark": (-1,), "both": (1, -1)}[cfg.polarity]

    out = []
    for pol in polarities:
        # 尺度选择用尺度归一化响应 R；显著性 z 只用作阈值。
        # 不能直接在 z 上做跨尺度 NMS：||σ²·LoG_σ|| 随 σ 增大而减小，z 会系统性偏向大尺度。
        r = pol * resp
        z = r / noise
        peaks = (r == ndi.maximum_filter(r, size=(3, 3, 3), mode="nearest")) & (z > cfg.z_thresh)
        for si, i, j in zip(*np.nonzero(peaks)):
            s = sig[si]
            if not _passes_edge_test(img, i, j, s, cfg.edge_ratio_max):
                continue
            c = _local_contrast(img, i, j, s, pol, sn)
            if c < cfg.contrast_thresh:
                continue
            H, W = img.shape
            dx = _parabola_offset(z[si, i, j - 1], z[si, i, j], z[si, i, j + 1]) if 0 < j < W - 1 else 0.0
            dy = _parabola_offset(z[si, i - 1, j], z[si, i, j], z[si, i + 1, j]) if 0 < i < H - 1 else 0.0
            out.append((j + 0.5 + dx, i + 0.5 + dy, s, z[si, i, j], c, pol))

    if not out:
        return np.zeros((0, 6))
    arr = np.array(out)
    arr = arr[np.argsort(-arr[:, 3])][: cfg.max_anchors]
    return arr


def _passes_edge_test(img, i, j, s, ratio_max) -> bool:
    r = int(np.ceil(4 * s)) + 2
    i0, i1 = max(i - r, 0), min(i + r + 1, img.shape[0])
    j0, j1 = max(j - r, 0), min(j + r + 1, img.shape[1])
    patch = img[i0:i1, j0:j1]
    ci, cj = i - i0, j - j0
    hxx = ndi.gaussian_filter(patch, s, order=(0, 2))[ci, cj]
    hyy = ndi.gaussian_filter(patch, s, order=(2, 0))[ci, cj]
    hxy = ndi.gaussian_filter(patch, s, order=(1, 1))[ci, cj]
    det = hxx * hyy - hxy ** 2
    if det <= 0:                       # 鞍点或一维结构
        return False
    tr = hxx + hyy
    return bool(tr * tr / det < ratio_max)


def _local_contrast(img, i, j, s, pol, sn) -> float:
    """中心圆（半径 √2σ）均值与环带（2σ~3.5σ）中位数之差，除以环带离散度与噪声之和。"""
    r_out = int(np.ceil(3.5 * s)) + 1
    i0, i1 = max(i - r_out, 0), min(i + r_out + 1, img.shape[0])
    j0, j1 = max(j - r_out, 0), min(j + r_out + 1, img.shape[1])
    yy, xx = np.mgrid[i0:i1, j0:j1]
    d = np.hypot(yy - i, xx - j)
    patch = img[i0:i1, j0:j1]
    center = patch[d <= max(np.sqrt(2) * s, 1.0)]
    ring = patch[(d >= 2 * s) & (d <= 3.5 * s)]
    if center.size == 0 or ring.size < 4:
        return 0.0
    med = np.median(ring)
    spread = 1.4826 * np.median(np.abs(ring - med))
    return float(pol * (center.mean() - med) / (spread + sn))


def anchors_to_boxes(anchors: np.ndarray, size_factor: float = 2 * np.sqrt(2)) -> np.ndarray:
    """由斑点尺度粗估一个正方形框（xyxy）：边长 ≈ size_factor·σ。

    这只是物理头的初值，size_factor 应在训练集上标定（预实验 1 会报告标定结果）。
    """
    if len(anchors) == 0:
        return np.zeros((0, 4))
    half = size_factor * anchors[:, 2] / 2
    return np.stack([anchors[:, 0] - half, anchors[:, 1] - half,
                     anchors[:, 0] + half, anchors[:, 1] + half], axis=1)
