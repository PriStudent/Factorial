"""NWD 相似度的 PyTorch 版本，用于 DETR 匈牙利匹配代价。

⚠ 状态：本环境无法安装 PyTorch，此文件【未运行过】，须先通过 tests/test_torch_parity.py。
公式逐项对应 mmdet-aitod 的 metric_calculator.py（mode='nwd'，weight=2，constant=12.7），
输入为【原图像素】坐标 xyxy：NWD 的常数 12.7 是按 AI-TOD 的绝对像素尺度定义的，
不能直接用在归一化坐标上。
"""
from __future__ import annotations

import torch


def pairwise_nwd(b1: torch.Tensor, b2: torch.Tensor, constant: float = 12.7, weight: float = 2.0,
                 eps: float = 1e-6) -> torch.Tensor:
    c1 = (b1[:, None, :2] + b1[:, None, 2:]) / 2
    c2 = (b2[None, :, :2] + b2[None, :, 2:]) / 2
    d = c1 - c2
    center = d[..., 0] ** 2 + d[..., 1] ** 2 + eps
    w1 = b1[:, None, 2] - b1[:, None, 0] + eps
    h1 = b1[:, None, 3] - b1[:, None, 1] + eps
    w2 = b2[None, :, 2] - b2[None, :, 0] + eps
    h2 = b2[None, :, 3] - b2[None, :, 1] + eps
    wh = ((w1 - w2) ** 2 + (h1 - h2) ** 2) / weight ** 2
    return torch.exp(-torch.sqrt(center + wh) / constant)
