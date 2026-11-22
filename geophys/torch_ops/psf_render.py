"""PSF 渲染与物理损失的 PyTorch 版本（可微，供训练时使用）。

状态（2026-11-22）：render_templates 与 NumPy 的 psf.render 逐元素一致（tests/test_torch_parity.py，CPU，通过）；
  physics_residual_per_window / physics_residual_loss / physics_residual_profile_sigma 与独立 NumPy 参考
  （psf.render + np.linalg.lstsq + MAD + Huber）在 float64 下一致到 1e-8，梯度有限且非零（同一测试文件，CPU，通过）。
  【尚未】在 GPU 上、float32 下、真实训练中运行过；lstsq 在 CUDA 上的行为未验证。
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


def physics_residual_per_window(windows: torch.Tensor, boxes: torch.Tensor, origins: torch.Tensor,
                                sigma: float, weights: torch.Tensor | None = None,
                                huber_delta: float = 1.345) -> torch.Tensor:
    """每个窗口一个损失值 (N,)：对 (b0,b1,b2,A) 闭式加权最小二乘，残差按 MAD 尺度归一后取 Huber 并对窗口像素求平均。

    windows: (N, S, S) 原图灰度窗口；boxes: (N,4) 预测框（原图像素 xyxy，梯度回传到这里）。
    weights: (N, S, S) 邻近目标掩膜等权重，可为 None。
    线性系数不用 no_grad 隔离：梯度同时经过模板与最小二乘解（变量投影）。
    已知弱点：MAD 的中位数是在全部 S×S 像素上取的，权重为 0（被掩膜）的像素残差恒为 0，会把中位数拉低。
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
    # torch.median 在元素个数为偶数时取较小的中间值；用 quantile(0.5) 得到通常定义的中位数（两个中间值的均值）
    scale = 1.4826 * torch.quantile(r.abs(), 0.5, dim=1, keepdim=True) + 1e-6
    hub = torch.nn.functional.huber_loss(r / scale, torch.zeros_like(r), delta=huber_delta, reduction="none")
    return hub.mean(dim=1)


def physics_residual_loss(windows: torch.Tensor, boxes: torch.Tensor, origins: torch.Tensor,
                          sigma: float, weights: torch.Tensor | None = None,
                          huber_delta: float = 1.345) -> torch.Tensor:
    """标量版本：per_window 的均值（与改动前的实现数值相同，每个窗口像素数相同）。"""
    return physics_residual_per_window(windows, boxes, origins, sigma, weights, huber_delta).mean()


def physics_residual_profile_sigma(windows: torch.Tensor, boxes: torch.Tensor, origins: torch.Tensor,
                                   sigmas=(0.6, 0.9, 1.3, 1.9, 2.8), weights: torch.Tensor | None = None,
                                   huber_delta: float = 1.345) -> torch.Tensor:
    """逐窗口在 σ 网格上取残差最小者 (N,)。σ 的选择不回传梯度（argmin 是离散的），所以没有全局 σ 常数要调；
    网格本身是常数，但它只是搜索范围。"""
    per = torch.stack([physics_residual_per_window(windows, boxes, origins, s, weights, huber_delta)
                       for s in sigmas], dim=0)                      # (K, N)
    return per.min(dim=0).values
