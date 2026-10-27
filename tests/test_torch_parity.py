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


if __name__ == "__main__":
    if torch is None:
        print("SKIP：未安装 PyTorch。请在 GPU 服务器的 env-dfine 环境中运行。")
        sys.exit(0)
    for f in (test_nwd_parity, test_render_parity_and_gradient):
        f()
        print("PASS", f.__name__)
