"""H12 feat 臂：加载冻结的 Dome-S EMA 骨干（只调用 Dome-DETR，不复制、不改 third_party）。

改动来源（manifest id）：
  dome.pkg.register_imports      导入 src 即注册全部组件
  dome.core.yaml_config / dome.core.yaml_config_model   YAMLConfig(配置).model 构建 DOME
  dome.train.no_pretrained_on_resume   从检查点加载时关闭 HGNetV2 预训练权重下载（与 train.py 相同的设置）
  dome.ema.state_dict / dome.solver.val_uses_ema       test-only 用 EMA 权重 → 加载 state["ema"]["module"]
  dome.model.backbone_forward    DOME.forward 先过 self.backbone；这里只调用 model.backbone
  dome.cfg.val_resize / dome.cfg.val_convert / dome.transforms.convert_pil   评测预处理 = RGB、Resize 800×800、/255、无归一化
与原实现的差异：只用骨干；整个模型构建后只保留 backbone（eval 模式、参数 requires_grad=False、调用方在 no_grad 下前向）。
  骨干输入按 Dome 评测预处理：torchvision.transforms.v2.Resize([800, 800])（Dome 的 Resize 即 register()(T.Resize)，
  src/data/transforms/_transforms.py:33）再 /255（load_image_dome）；Dome 的预测已映射回原图坐标，所以 feat 臂把窗口坐标乘以 (800/W, 800/H)。
  head 臂用原图（load_image，任意尺寸）。AI-TOD-v2 中不是 800×800 的图像：train_sub 3 张、test 4 张、holdout 0 张（2026-11-23 统计）。
运行状态：tests/test_h12.py::test_dome_backbone_matches_full_forward（需要检查点与 GPU，运行结果见该文件的运行记录）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOME_DIR = os.path.join(ROOT, "third_party", "Dome-DETR")
DEFAULT_CONFIG = os.path.join(DOME_DIR, "configs", "dome", "Dome-S-AITOD.yml")
INPUT_SIZE = (800, 800)


def _import_dome():
    if DOME_DIR not in sys.path:
        sys.path.insert(0, DOME_DIR)
    import src  # noqa: F401  dome.pkg.register_imports
    from src.core import YAMLConfig
    return YAMLConfig


def build_model(ckpt, config=DEFAULT_CONFIG):
    """返回加载了 EMA 权重、处于 eval 模式的完整 DOME 模型（CPU）。"""
    YAMLConfig = _import_dome()
    cfg = YAMLConfig(os.path.abspath(config))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    model = cfg.model
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["ema"]["module"])
    return model.eval()


def load_backbone(ckpt, device, config=DEFAULT_CONFIG):
    bb = build_model(ckpt, config).backbone.to(device).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    return bb


def load_image(path):
    """原图 RGB uint8 张量 (3, H, W)，任意尺寸；= pil_to_tensor(Image.open(p).convert('RGB'))。浮点化 /255 在 GPU 上做。"""
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()


def load_image_dome(path):
    """Dome 评测预处理的 uint8 部分：RGB → v2.Resize([800, 800]) → pil_to_tensor；返回 (张量 (3, 800, 800), 原图 (W, H))。"""
    from PIL import Image
    from torchvision.transforms import v2
    with Image.open(path) as im:
        im = im.convert("RGB")
        wh = im.size
        im = v2.Resize(list(INPUT_SIZE))(im)
        a = np.asarray(im, dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous(), wh


def to_float(img_u8):
    return img_u8.float() / 255.0
