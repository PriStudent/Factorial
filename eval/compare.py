"""两个方法的配对比较（实验规则：“提升”只能在按图像配对自助法 95% 区间不含 0 时使用）。

  python scripts/run.py --phase P2 --hypothesis H4 --seed 0 --note "test" -- \\
      python -m eval.compare --dataset aitodv2 --pred-a <本方法预测> --pred-b <基线预测> \\
      --metrics AP AP_verytiny AP_tiny --n-boot 1000 --out {out}
多个种子：每个种子各跑一次，结论要求每个种子的区间都不含 0，或对种子平均后的预测分别比较（在 claims 中写明用的哪种）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import extras
from .evaluate import DATASETS, ROOT, sha256
from .np_cocoeval import COCOEvalNP


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    p.add_argument("--pred-a", required=True)
    p.add_argument("--pred-b", required=True)
    p.add_argument("--gt")
    p.add_argument("--metrics", nargs="+", default=["AP"])
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--restrict-pred-to-gt", action="store_true",
                   help="H14-B section 13.8: drop predictions whose image_id is not in the GT subset before evaluation (strict default preserved)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rel, pfn, ignore, _ = DATASETS[a.dataset]
    gt_path = a.gt or os.path.join(os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data")), rel)
    gt = json.load(open(gt_path, encoding="utf-8"))
    gt_ids = {int(im["id"]) for im in gt["images"]} if a.restrict_pred_to_gt else None
    Es = []
    n_dropped = []
    for path in (a.pred_a, a.pred_b):
        d = json.load(open(path, encoding="utf-8"))
        if gt_ids is not None:
            before = len(d)
            d = [x for x in d if int(x["image_id"]) in gt_ids]
            n_dropped.append(before - len(d))
        if ignore:
            d = extras.filter_ignore_regions(gt, d, 0.5)
        Es.append(COCOEvalNP(gt, d, pfn()).evaluate())
    res = dict(dataset=a.dataset, gt_sha256=sha256(gt_path), pred_a=a.pred_a, pred_a_sha256=sha256(a.pred_a),
               pred_b=a.pred_b, pred_b_sha256=sha256(a.pred_b),
               restrict_pred_to_gt=bool(a.restrict_pred_to_gt), n_pred_dropped_oog=n_dropped, comparisons={})
    allr = extras.paired_bootstrap_multi(Es[0], Es[1], a.metrics, n_boot=a.n_boot, seed=a.seed)
    for m in a.metrics:
        r = allr[m]
        r["ci_excludes_0"] = bool(r["ci95"][0] > 0 or r["ci95"][1] < 0)
        res["comparisons"][m] = r
        print(m, r)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
