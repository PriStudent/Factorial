"""H12 数据：划分路径（唯一来源 scripts/make_cmd.SPLITS）、训练样本文件、按图像组织的图像加载。"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

from experiments.h12 import dome_backbone

ROOT = dome_backbone.ROOT
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from make_cmd import SPLITS  # noqa: E402

SAMPLE_KEYS = ("image_id", "category_id", "score", "pbox", "gbox")


def data_root():
    return os.path.abspath(os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data")))


def split_paths(dataset, split):
    """返回 (图像目录, 标注文件) 的绝对路径。"""
    img, ann = SPLITS[dataset][split]
    r = data_root()
    return os.path.join(r, img), os.path.join(r, ann)


def file_names(gt):
    return {im["id"]: im["file_name"] for im in gt["images"]}


def save_samples(path, s):
    np.savez(path, **{k: s[k] for k in SAMPLE_KEYS})


def load_samples(path):
    z = np.load(path)
    s = {k: z[k] for k in SAMPLE_KEYS}
    order = np.argsort(s["image_id"], kind="mergesort")       # 按图像连续存放，组内保持原顺序
    return {k: v[order] for k, v in s.items()}


def group_by_image(image_ids):
    """image_ids 已按图像排好序 → (唯一图像 id, 每个图像在数组中的 [起, 止))。"""
    ids, start, cnt = np.unique(image_ids, return_index=True, return_counts=True)
    return ids, np.stack([start, start + cnt], axis=1)


def epoch_batches(n_images, batch_images, rng):
    """一个 epoch 的批次：图像下标的随机排列，每 batch_images 张一批（最后一批可以不满）。"""
    perm = rng.permutation(n_images)
    return [perm[i:i + batch_images].tolist() for i in range(0, n_images, batch_images)]


MODE = {"head": "orig", "feat": "dome", "box": "none", "comb": "dome"}   # comb: section 13.1 reuses Dome-preprocessed image (identity resize for 800x800)


class ImageSet(torch.utils.data.Dataset):
    """按下标返回 (下标, 图像)。mode：orig = 原图 uint8（head）；dome = (Dome 预处理的 800×800 uint8, 原图 (W, H))（feat）；
    none = None（box 臂不读图像，批次组成不变）。"""

    def __init__(self, paths, mode):
        assert mode in ("orig", "dome", "none"), mode
        self.paths, self.mode = list(paths), mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self.mode == "orig":
            return i, dome_backbone.load_image(self.paths[i])
        if self.mode == "dome":
            return i, dome_backbone.load_image_dome(self.paths[i])
        return i, None


def collate(items):
    return [i for i, _ in items], [x for _, x in items]


def loader(paths, batches, mode, workers):
    load = mode != "none"
    return torch.utils.data.DataLoader(ImageSet(paths, mode), batch_sampler=batches, collate_fn=collate,
                                       num_workers=workers if load else 0, pin_memory=load)
