"""H12 步骤 2/3：从检测器在 train_sub 上的预测构建精修头的训练样本（设计第 3 节“训练目标”）。

与 H9 相同的匹配（experiments/diag_size_center.match：按 (图, 类) 分组、每组按分数取前 maxDets[-1]、IoU ≥ 0.1 一对一贪心），
保留被匹配且预测框边长 sqrt(w·h) < 16 px 的预测。输出 samples.npz（与 --out 同目录）：
  image_id, category_id, score, pbox（预测 xywh）, gbox（匹配 gt 的 xywh）
目标残差依赖上下文倍数 c，在训练时由 geometry.encode 计算，不存进样本文件。

  python scripts/run.py --phase P2 --hypothesis H12 --seed 0 --note "..." -- \\
      python -m experiments.h12.build_samples --dataset aitodv2 --split train_sub --pred <predictions_train_sub.json> --out {out}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from eval.evaluate import sha256  # noqa: E402
from eval.np_cocoeval import params_aitod  # noqa: E402
from experiments.diag_size_center import match  # noqa: E402
from experiments.h12 import data as D  # noqa: E402
from experiments.h12 import geometry as G  # noqa: E402

BANDS = ((0, 8), (8, 16), (16, 32), (32, 1e5))
BAND_NAMES = ("verytiny", "tiny", "small", "medium")


def small_mask(dets):
    return G.applies(np.array([d["bbox"] for d in dets], np.float64).reshape(-1, 4))


def build(gt, dets, max_det, small=None):
    m = match(gt, dets, max_det)
    small = small_mask(dets) if small is None else small
    keep = sorted(i for i in m if small[i])
    s = dict(image_id=np.array([dets[i]["image_id"] for i in keep], np.int64),
             category_id=np.array([dets[i]["category_id"] for i in keep], np.int64),
             score=np.array([dets[i]["score"] for i in keep], np.float32),
             pbox=np.array([dets[i]["bbox"] for i in keep], np.float64).reshape(-1, 4),
             gbox=np.array([m[i]["bbox"] for i in keep], np.float64).reshape(-1, 4))
    return s, len(m)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="aitodv2", choices=sorted(D.SPLITS))
    p.add_argument("--split", default="train_sub")
    p.add_argument("--pred", required=True)
    p.add_argument("--gt", help="默认取 make_cmd.SPLITS 中该划分的标注")
    p.add_argument("--seed", type=int, default=0, help="不使用（构建是确定的）；run.py 约定")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    gt_path = a.gt or D.split_paths(a.dataset, a.split)[1]
    t0 = time.perf_counter()
    gt = json.load(open(gt_path, encoding="utf-8"))
    dets = json.load(open(a.pred, encoding="utf-8"))
    t_load = time.perf_counter() - t0
    small = small_mask(dets)
    n_small = int(small.sum())
    t0 = time.perf_counter()
    s, n_matched = build(gt, dets, params_aitod().maxDets[-1], small)
    t_match = time.perf_counter() - t0
    out_dir = os.path.dirname(os.path.abspath(a.out))
    sp = os.path.join(out_dir, "samples.npz")
    D.save_samples(sp, s)
    gside = G.side(s["gbox"])
    by_band = {n: int(((gside >= lo) & (gside < hi)).sum()) for n, (lo, hi) in zip(BAND_NAMES, BANDS)}
    res = dict(dataset=a.dataset, split=a.split, gt=gt_path, gt_sha256=sha256(gt_path), pred=a.pred, pred_sha256=sha256(a.pred),
               n_dets=len(dets), n_dets_small=n_small, n_matched_all=n_matched, n_samples=int(len(s["image_id"])),
               n_images_with_samples=int(len(np.unique(s["image_id"]))), n_images=len(gt["images"]),
               samples_by_gt_band=by_band, samples="samples.npz", samples_sha256=sha256(sp),
               t_load_s=t_load, t_match_s=t_match)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("n_dets", "n_dets_small", "n_matched_all", "n_samples", "n_images_with_samples")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
