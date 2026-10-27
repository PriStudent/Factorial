"""预实验 1：几何锚点质量（不需要训练，CPU 可跑）。关口 1 的判据之一。

统计 GCM 锚点相对 GT 的：
  - 召回率：GT 中心 max(2px, 0.5·边长) 范围内有锚点的比例，按 AI-TOD 尺寸档分组
  - 中心误差（像素）：命中锚点到 GT 中心的距离
  - 伪峰：不落在任何 GT 附近的锚点；报告“每张图伪峰数”和“每个 GT 对应的伪峰数”

关口 1 的判定（写进提案的时间线）：若加了显著性检验和局部对比度后，
“每个 GT 对应的伪峰数”仍远大于 1，GCM 只能作为辅助查询，不能作为主要锚点来源。

用法：
  python experiments/pre1_gcm_anchor_quality.py --synthetic --clutter 20
  python experiments/pre1_gcm_anchor_quality.py --coco aitodv2_test.json --images images/test --max-images 500
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geophys.core_np import gcm, metrics  # noqa: E402
from geophys.synth import make_scene  # noqa: E402
from experiments.pre2_pgbr_oracle import load_coco, size_bin  # noqa: E402


def evaluate_image(img, gt, cfg):
    a = gcm.detect_anchors(img, cfg)
    c = (gt[:, :2] + gt[:, 2:]) / 2
    side = np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]))
    radius = np.maximum(2.0, 0.5 * side)
    if len(a):
        d = np.linalg.norm(a[:, None, :2] - c[None], axis=2)          # (K, N)
        hit_gt = (d <= radius[None]).any(0)
        hit_anchor = (d <= radius[None]).any(1)
        dmin = d.min(0)
    else:
        hit_gt = np.zeros(len(gt), bool)
        hit_anchor = np.zeros(0, bool)
        dmin = np.full(len(gt), np.inf)
    rows = [dict(bin=size_bin(g[2] - g[0], g[3] - g[1]), hit=bool(h), cerr=float(e))
            for g, h, e in zip(gt, hit_gt, dmin)]
    return rows, int((~hit_anchor).sum()), len(a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--clutter", type=float, default=0.0)
    p.add_argument("--coco")
    p.add_argument("--images")
    p.add_argument("--max-images", type=int, default=200)
    p.add_argument("--z-thresh", type=float, default=5.0)
    p.add_argument("--contrast-thresh", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0, help="合成模式的场景种子偏移")
    p.add_argument("--out", default="pre1_result.json")
    a = p.parse_args()
    cfg = gcm.GCMConfig(z_thresh=a.z_thresh, contrast_thresh=a.contrast_thresh)

    rows, fp, n_anchor, n_img = [], 0, 0, 0
    if a.synthetic:
        it = (make_scene(n_obj=12, size_range=(3.0, 20.0), noise_sigma=2.0, clutter=a.clutter,
                         seed=2000 + s + 100000 * a.seed)[:2] for s in range(a.max_images))
    else:
        it = load_coco(a.coco, a.images, a.max_images)
    for img, gt in it:
        r, f, k = evaluate_image(img, gt, cfg)
        rows += r
        fp += f
        n_anchor += k
        n_img += 1

    summ = {}
    for name in ["all"] + list(metrics.AITOD_AREA_RANGES):
        r = [x for x in rows if name == "all" or x["bin"] == name]
        if r:
            hits = [x for x in r if x["hit"]]
            summ[name] = dict(n=len(r), recall=len(hits) / len(r),
                              cerr_median=float(np.median([x["cerr"] for x in hits])) if hits else None)
    summ["false_peaks_per_image"] = fp / max(n_img, 1)
    summ["false_peaks_per_gt"] = fp / max(len(rows), 1)
    summ["anchors_per_image"] = n_anchor / max(n_img, 1)
    with open(a.out, "w") as f:
        json.dump(dict(args=vars(a), summary=summ), f, indent=2, ensure_ascii=False)
    for k, v in summ.items():
        print(k, v)


if __name__ == "__main__":
    main()
