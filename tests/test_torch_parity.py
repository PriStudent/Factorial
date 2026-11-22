"""PyTorch 实现与已测试的 NumPy 参考实现的数值一致性检查。在 GPU 服务器上首先运行。

本环境没有 PyTorch，运行时会直接跳过并提示。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch
except ImportError:
    torch = None

from geophys.core_np import metrics, psf  # noqa: E402


def test_nwd_parity():
    from geophys.torch_ops.nwd import pairwise_nwd
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 50, (20, 2)); a = np.concatenate([a, a + rng.uniform(2, 20, (20, 2))], 1)
    b = rng.uniform(0, 50, (15, 2)); b = np.concatenate([b, b + rng.uniform(2, 20, (15, 2))], 1)
    ref = metrics.pairwise_nwd(a, b)
    out = pairwise_nwd(torch.tensor(a), torch.tensor(b)).numpy()
    assert np.abs(ref - out).max() < 1e-9


def test_render_parity_and_gradient():
    from geophys.torch_ops.psf_render import render_templates
    box = np.array([5.3, 6.1, 11.7, 13.2])
    ref = psf.render(box, (20, 20), (0.0, 0.0), 0.8, A=1.0)
    bt = torch.tensor(box[None], requires_grad=True)
    out = render_templates(bt, torch.zeros(1, 2, dtype=bt.dtype), 20, 0.8)[0]
    assert np.abs(out.detach().numpy() - ref).max() < 1e-9
    out.sum().backward()
    assert torch.isfinite(bt.grad).all()


def _np_residual(win, box, origin, sigma, w, delta=1.345):
    """独立的 NumPy 参考：用 psf.render 生成模板，np.linalg.lstsq 解 (b0,b1,b2,A)，MAD 归一后取 Huber 的像素平均。"""
    S = win.shape[0]
    T = psf.render(box, (S, S), origin, sigma, A=1.0).ravel()          # 无背景、单位幅度
    yy, xx = np.mgrid[0:S, 0:S]
    X = np.stack([np.ones(S * S), (xx - S / 2).ravel(), (yy - S / 2).ravel(), T], axis=1)
    sw = np.sqrt(w.ravel())
    coef = np.linalg.lstsq(X * sw[:, None], win.ravel() * sw, rcond=None)[0]
    r = win.ravel() * sw - (X * sw[:, None]) @ coef
    z = r / (1.4826 * np.median(np.abs(r)) + 1e-6)
    h = np.where(np.abs(z) <= delta, 0.5 * z ** 2, delta * (np.abs(z) - 0.5 * delta))
    return h.mean()


def _make_windows(n=5, S=24, seed=0):
    rng = np.random.default_rng(seed)
    wins, boxes, origins, ws = [], [], [], []
    for _ in range(n):
        o = np.array([rng.integers(0, 50), rng.integers(0, 50)], float)
        b = np.array([o[0] + 8 + rng.random() * 2, o[1] + 8 + rng.random() * 2, 0, 0])
        b[2], b[3] = b[0] + 4 + rng.random() * 4, b[1] + 4 + rng.random() * 4
        img = psf.render(b, (S, S), tuple(o), 1.2, A=40.0, bg=(100.0, 0.3, -0.2)) + rng.normal(0, 2.0, (S, S))
        w = np.ones((S, S))
        w[:4, :6] = 0.0                                                  # 模拟被邻近目标掩掉的像素
        wins.append(img)
        boxes.append(b + rng.normal(0, 0.4, 4))                          # 预测框 = 真框 + 扰动
        origins.append(o)
        ws.append(w)
    return np.array(wins), np.array(boxes), np.array(origins), np.array(ws)


def test_physics_residual_reference_and_gradient():
    from geophys.torch_ops.psf_render import (physics_residual_loss, physics_residual_per_window,
                                              physics_residual_profile_sigma)
    wins, boxes, origins, ws = _make_windows()
    S = wins.shape[1]
    bt = torch.tensor(boxes, dtype=torch.float64, requires_grad=True)
    args = (torch.tensor(wins), bt, torch.tensor(origins))
    per = physics_residual_per_window(*args, 1.2, torch.tensor(ws))
    ref = np.array([_np_residual(wins[i], boxes[i], origins[i], 1.2, ws[i]) for i in range(len(wins))])
    assert np.abs(per.detach().numpy() - ref).max() < 1e-8, (per.detach().numpy(), ref)
    # 标量版本 = 逐窗口均值
    sc = physics_residual_loss(*args, 1.2, torch.tensor(ws))
    assert abs(sc.item() - ref.mean()) < 1e-8
    # σ 网格版本：每个窗口等于各 σ 参考值的最小值
    grid = (0.6, 1.2, 2.4)
    prof = physics_residual_profile_sigma(*args, sigmas=grid, weights=torch.tensor(ws))
    ref_p = np.array([min(_np_residual(wins[i], boxes[i], origins[i], s, ws[i]) for s in grid) for i in range(len(wins))])
    assert np.abs(prof.detach().numpy() - ref_p).max() < 1e-8
    # 梯度：有限且非零（回传到预测框）
    prof.sum().backward()
    assert torch.isfinite(bt.grad).all() and bt.grad.abs().sum() > 0


if __name__ == "__main__":
    if torch is None:
        print("SKIP：未安装 PyTorch。请在 GPU 服务器的 env-dfine 环境中运行。")
        sys.exit(0)
    for f in (test_nwd_parity, test_render_parity_and_gradient, test_physics_residual_reference_and_gradient):
        f()
        print("PASS", f.__name__)
