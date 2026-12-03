"""H12 精修头：窗口采样与网络（设计第 3 节）。head / box / feat 三个臂共用 RefineNet，只有窗口里的输入不同。

窗口采样（三个臂同一份代码）：torch.nn.functional.grid_sample（双线性，padding_mode="zeros"，align_corners=False）。
  特征图步长 s 的格子 k 覆盖原图 [k·s, (k+1)·s)，原图连续坐标 x 对应特征连续坐标 x/s，归一化坐标 2·(x/s)/W_s − 1
  （align_corners=False 时 −1 是第 0 格的左边缘），所以 s = 1（像素）与 s = 4/8/16/32（骨干特征）覆盖原图上同一个窗口。
  窗口边长 S ≤ 4·16 = 64 px（c ≤ 4，只处理边长 < 16 px 的框），输出 64×64，每个输出格点不大于一个像素，单点双线性即重采样。
  越界补 0（设计“越界补 0”）。
  与 RefineBox 的 ROI Align（torchvision.ops.roi_align）的差异：roi_align 在 [−1, 0) 内取边缘值而不是 0；这里统一用补 0。
feat 臂：骨干 4 层输出各经一个可训练 1×1 卷积降到 64 通道（先降维、再采样：降维是逐点线性映射，与先采样再降维只在越界补 0 处差一个偏置项），
  4 层拼接为 256 通道。
网络：4 个块（3×3 卷积 stride 2 + BN + ReLU，通道 32/64/96/128，64→32→16→8→4），全局平均池化，与标量（log w、log h、分数）和 8 维类别嵌入拼接，
  2 层 MLP（隐藏 128）输出 4 个数；最后一层初始化为 0（初始输出 = 不改框）。
状态：tests/test_h12.py 覆盖（运行结果见该文件的运行记录）。
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.h12 import geometry as G

ARMS = ("head", "box", "feat", "comb")   # comb: head+feat concat (H14-B section 13.1)
BACKBONE_CHANNELS = (64, 256, 512, 1024)    # manifest dome.cfg.s_aitod_backbone_channels
BACKBONE_STRIDES = (4, 8, 16, 32)           # manifest dome.cfg.s_aitod_feat_strides
FEAT_REDUCED = 64
EMB = 8
HIDDEN = 128
BLOCKS = (32, 64, 96, 128)


def sample_windows(fmap, xs, ys, stride):
    """fmap: (C, H, W)；xs, ys: (N, OUT) 原图连续坐标（geometry.window_grid）→ (N, C, OUT, OUT)，第 2 维是 y（v），第 3 维是 x（u）。"""
    C, H, W = fmap.shape
    N, out = xs.shape
    if N == 0:
        return fmap.new_zeros((0, C, out, out))
    gx = 2.0 * (xs / stride) / W - 1.0
    gy = 2.0 * (ys / stride) / H - 1.0
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), dim=-1)   # (N, OUT_v, OUT_u, 2)
    grid = grid.reshape(1, N * out, out, 2).to(fmap.dtype)
    s = F.grid_sample(fmap[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)   # (1, C, N·OUT, OUT)
    return s.reshape(C, N, out, out).permute(1, 0, 2, 3)


def grid_tensors(xywh, c, device):
    xs, ys = G.window_grid(np.asarray(xywh, np.float64).reshape(-1, 4), c)
    return (torch.as_tensor(xs, dtype=torch.float32, device=device),
            torch.as_tensor(ys, dtype=torch.float32, device=device))


def soft_argmax_2d(heat):
    """heat (N, H, W) logits → (N, 2) 位置期望 (x, y)，以窗口边长为单位、原点在窗口中心；全相等时为 0。"""
    n, h, w = heat.shape
    p = torch.softmax(heat.reshape(n, -1).float(), dim=1).reshape(n, h, w)
    x = (torch.arange(w, device=heat.device, dtype=p.dtype) + 0.5) / w - 0.5
    y = (torch.arange(h, device=heat.device, dtype=p.dtype) + 0.5) / h - 0.5
    return torch.stack([(p.sum(dim=1) * x).sum(dim=1), (p.sum(dim=2) * y).sum(dim=1)], dim=1)


class RefineNet(nn.Module):
    def __init__(self, in_ch, n_cls, pos=False):
        super().__init__()
        layers, ci = [], in_ch
        for co in BLOCKS:
            layers += [nn.Conv2d(ci, co, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
            ci = co
        self.conv = nn.Sequential(*layers)
        self.emb = nn.Embedding(n_cls, EMB)
        self.mlp = nn.Sequential(nn.Linear(BLOCKS[-1] + 3 + EMB, HIDDEN), nn.ReLU(inplace=True), nn.Linear(HIDDEN, 4))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.heat = None
        if pos:   # P3-3：中心热图分支，接在第 1 个卷积块（32×32）上
            hl, ci = [], BLOCKS[0]
            for d in (1, 2, 4):
                hl += [nn.Conv2d(ci, BLOCKS[0], 3, padding=d, dilation=d, bias=False), nn.BatchNorm2d(BLOCKS[0]), nn.ReLU(inplace=True)]
            hl.append(nn.Conv2d(BLOCKS[0], 1, 1))
            nn.init.zeros_(hl[-1].weight)
            nn.init.zeros_(hl[-1].bias)
            self.heat = nn.Sequential(*hl)

    def forward(self, win, scal, cls):
        if isinstance(win, tuple):
            # section 13.6: win = (a, b) are the channel groups of one concatenated window. conv(cat[a, b]) = conv_a(a) + conv_b(b) with the
            # same weight split along input channels, so the large concatenated tensor is never materialised (same parameters, same function).
            first = self.conv[0]
            a_ch = win[0].shape[1]
            w = first.weight
            x = F.conv2d(win[0], w[:, :a_ch], None, first.stride, first.padding) +                 F.conv2d(win[1], w[:, a_ch:], None, first.stride, first.padding)
            f = self.conv[1:](x).mean(dim=(2, 3))
        elif self.heat is not None:
            low = self.conv[:3](win)
            f = self.conv[3:](low).mean(dim=(2, 3))
            out = self.mlp(torch.cat([f, scal, self.emb(cls)], dim=1))
            xy = soft_argmax_2d(self.heat(low)[:, 0])
            return torch.cat([out[:, :2].float() + xy, out[:, 2:].float()], dim=1)
        else:
            f = self.conv(win).mean(dim=(2, 3))
        return self.mlp(torch.cat([f, scal, self.emb(cls)], dim=1))


class Refiner(nn.Module):
    """arm ∈ ARMS。windows() 生成一张图上若干框的输入窗口；forward() 输出残差 (dx/S, dy/S, dlog w, dlog h)（未裁剪）。"""

    def __init__(self, arm, c, n_cls, pos=False):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        if pos and arm not in ("head", "box"):
            raise ValueError("pos 只支持 head、box")
        self.arm, self.c, self.n_cls, self.pos = arm, float(c), int(n_cls), bool(pos)
        if arm == "feat":
            self.reduce = nn.ModuleList(nn.Conv2d(ch, FEAT_REDUCED, 1) for ch in BACKBONE_CHANNELS)
            in_ch = FEAT_REDUCED * len(BACKBONE_CHANNELS)
        elif arm == "comb":                                   # section 13.1: head pixels (3) + reduced feat (64 x 4)
            self.reduce = nn.ModuleList(nn.Conv2d(ch, FEAT_REDUCED, 1) for ch in BACKBONE_CHANNELS)
            in_ch = 3 + FEAT_REDUCED * len(BACKBONE_CHANNELS)
        else:
            in_ch = 3
        self.net = RefineNet(in_ch, n_cls, pos)

    def reduce_feats(self, feats):
        """feats: 骨干 4 层输出（B, C_l, H_l, W_l）→ 降维后的 4 层（B, 64, H_l, W_l）。"""
        return [r(f) for r, f in zip(self.reduce, feats)]

    def windows(self, xywh, image=None, reduced=None, device=None, scale=(1.0, 1.0), parts=False):
        """一张图：image 原图 (3, H, W) float [0,1]（head、comb）；reduced：该图 4 层降维特征 [(64, H_l, W_l)]（feat、comb），
        它们来自 Dome 预处理后的 800×800 输入，scale = (800/W, 800/H) 把原图坐标换到该输入；box 臂不用图像。
        comb（section 13.1、13.5）：head 窗口（3 ch）与 feat 窗口（256 ch）沿通道维拼接；image 是 Dome 预处理后的 800×800 张量，两部分都在缩放后的坐标上采样
        （原图为 800×800 时 scale = 1，与 head 臂逐位相同）。"""
        n = len(xywh)
        if self.arm == "box":
            return torch.zeros((n, 3, G.OUT, G.OUT), device=device)
        if self.arm == "comb":
            if image is None or reduced is None:
                raise ValueError("comb needs both image and reduced")
            xs, ys = grid_tensors(xywh, self.c, image.device)
            xs, ys = xs * scale[0], ys * scale[1]     # section 13.5: image is the Dome-resized 800x800 tensor; identity for 800x800 originals
            w_head = sample_windows(image, xs, ys, 1)
            w_feat = torch.cat([sample_windows(f, xs, ys, s) for f, s in zip(reduced, BACKBONE_STRIDES)], dim=1)
            if parts:                                  # section 13.6: keep the two channel groups separate (no concatenated copy)
                return w_head, w_feat
            return torch.cat([w_head, w_feat], dim=1)
        ref = image if self.arm == "head" else reduced[0]
        xs, ys = grid_tensors(xywh, self.c, ref.device)
        if self.arm == "head":
            return sample_windows(image, xs, ys, 1)
        xs, ys = xs * scale[0], ys * scale[1]
        return torch.cat([sample_windows(f, xs, ys, s) for f, s in zip(reduced, BACKBONE_STRIDES)], dim=1)

    def forward(self, win, scal, cls):
        return self.net(win, scal, cls)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))
