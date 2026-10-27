"""从 trainval 中按图像随机划出留出验证集（D-AITOD-3）。

为什么必须有：Dome-DETR/D-FINE 系的训练循环在 stop_epoch 时会重新加载“验证集上最好”的 best_stg1.pth
继续训练（Dome-DETR@2dde3bc:src/solver/det_solver.py:70-73,143-151，source_audit F24）。官方配置的验证集
就是 test，因此测试集信息直接进入了训练过程。本项目的受控对比一律用留出集做训练中的验证。

  python scripts/data/make_holdout.py --ann data/coco/aitodv2/annotations/trainval.json \
      --frac 0.05 --seed 0 --out-train data/coco/aitodv2/annotations/train_sub.json \
      --out-holdout data/coco/aitodv2/annotations/holdout.json
划分只由 (输入文件内容, frac, seed) 决定：按 image id 排序后用 numpy 的 default_rng(seed) 置换。
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def split(coco, frac, seed):
    ids = sorted(im["id"] for im in coco["images"])
    n = int(round(len(ids) * frac))
    if not 0 < n < len(ids):
        raise ValueError(f"frac={frac} 对 {len(ids)} 张图不可用")
    perm = np.random.default_rng(seed).permutation(len(ids))
    hold = {ids[i] for i in perm[:n]}

    def sub(keep):
        return {"info": dict(coco.get("info", {}), holdout=dict(frac=frac, seed=seed, part="holdout" if keep is hold else "train_sub")),
                "images": [im for im in coco["images"] if (im["id"] in hold) == (keep is hold)],
                "annotations": [a for a in coco["annotations"] if (a["image_id"] in hold) == (keep is hold)],
                "categories": coco["categories"]}
    return sub(None), sub(hold)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ann", required=True)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-train", required=True)
    p.add_argument("--out-holdout", required=True)
    a = p.parse_args()
    tr, ho = split(json.load(open(a.ann, encoding="utf-8")), a.frac, a.seed)
    json.dump(tr, open(a.out_train, "w", encoding="utf-8"))
    json.dump(ho, open(a.out_holdout, "w", encoding="utf-8"))
    print(f"train_sub {len(tr['images'])} 图 / holdout {len(ho['images'])} 图（frac={a.frac}, seed={a.seed}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
