"""PSF 渲染与物理损失的 PyTorch 版本（可微，供训练时使用）。

⚠ 状态：本环境无法安装 PyTorch，此文件【未运行过】。
  数学与 geophys/core_np/psf.py 逐项对应；上 GPU 服务器后必须先跑
  tests/test_torch_parity.py，与已测试的 NumPy 参考实现做数值比对，通过后才能用于训练。
"""
from __future__ import annotations

import math

import torch

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _ndtr(t: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(t / _SQRT2))


def _psi(t: torch.Tensor) -> torch.Tensor:
    return t * _ndtr(t) + torch.exp(-0.5 * t * t) / _SQRT2PI


def edge_profile(coords: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sigma: float) -> torch.Tensor:
    """coords: (W,) 像素左边界；lo/hi: (N,) → (N, W)。对 lo/hi 可微。"""
    s = max(float(sigma), 1e-6)
    a = coords[None, :]
    b = a + 1.0
    lo = lo[:, None]
    hi = hi[:, None]
    return s * (_psi((b - lo) / s) - _psi((a - lo) / s) - _psi((b - hi) / s) + _psi((a - hi) / s))


def render_templates(boxes: torch.Tensor, origins: torch.Tensor, size: int, sigma: float) -> torch.Tensor:
    """boxes: (N,4) 原图 xyxy；origins: (N,2) 每个窗口左上角；返回 (N, size, size) 单位幅度模板。"""
    grid = torch.arange(size, device=boxes.device, dtype=boxes.dtype)
    xs = origins[:, 0:1] + grid[None]                              # (N, size)
    ys = origins[:, 1:2] + grid[None]
    s = max(float(sigma), 1e-6)

    def prof(c, lo, hi):
        a, b = c, c + 1.0
        lo, hi = lo[:, None], hi[:, None]
        return s * (_psi((b - lo) / s) - _psi((a - lo) / s) - _psi((b - hi) / s) + _psi((a - hi) / s))

    ex = prof(xs, boxes[:, 0], boxes[:, 2])                        # (N, size)
    ey = prof(ys, boxes[:, 1], boxes[:, 3])
    return ey[:, :, None] * ex[:, None, :]


def physics_residual_loss(windows: torch.Tensor, boxes: torch.Tensor, origins: torch.Tensor,
                          sigma: float, weights: torch.Tensor | None = None,
                          huber_delta: float = 1.345) -> torch.Tensor:
    """训练用物理损失：每个窗口内对 (b0,b1,b2,A) 闭式加权最小二乘，残差取 Huber 后求平均。

    windows: (N, S, S) 原图灰度窗口；boxes: (N,4) 预测框（原图像素 xyxy，梯度回传到这里）。
    weights: (N, S, S) 邻近目标掩膜等权重，可为 None。
    返回标量损失。线性系数在 no_grad 外求解，梯度同时经过模板与最小二乘解（变量投影）。
    """
    N, S, _ = windows.shape
    T = render_templates(boxes, origins, S, sigma).reshape(N, -1)  # (N, P)
    yy, xx = torch.meshgrid(torch.arange(S, device=boxes.device, dtype=boxes.dtype),
                            torch.arange(S, device=boxes.device, dtype=boxes.dtype), indexing="ij")
    ones = torch.ones_like(T)
    gx = (xx - S / 2).reshape(1, -1).expand_as(T)
    gy = (yy - S / 2).reshape(1, -1).expand_as(T)
    X = torch.stack([ones, gx, gy, T], dim=-1)                     # (N, P, 4)
    y = windows.reshape(N, -1)
    w = torch.ones_like(y) if weights is None else weights.reshape(N, -1)
    sw = w.sqrt()
    Xw = X * sw[..., None]
    yw = y * sw
    coef = torch.linalg.lstsq(Xw, yw[..., None]).solution          # (N, 4, 1)
    r = (yw - (Xw @ coef).squeeze(-1))
    scale = 1.4826 * r.abs().median(dim=1, keepdim=True).values + 1e-6
    return torch.nn.functional.huber_loss(r / scale, torch.zeros_like(r), delta=huber_delta)
