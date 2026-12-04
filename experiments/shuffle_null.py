"""交互份额的打乱对照（H9；规则见 docs/phases/P3_inference_loop_ir.md “交互份额的打乱对照”）。

匹配预测的尺寸误差在（gt 面积档，类别）组内置换，中心不动；用同一评测器算各档 AP 与交互份额。
  python -m experiments.shuffle_null --dataset visdrone_sizebands --gt <test.json> --pred <predictions_test.json> \
      --perm-seeds 0 1 2 --seed 0 --out {out}
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import extras  # noqa: E402
from eval.evaluate import DATASETS, sha256  # noqa: E402
from eval.np_cocoeval import COCOEvalNP  # noqa: E402
from experiments.diag_size_center import make_variant, match  # noqa: E402

BANDS = ("AP_verytiny", "AP_tiny", "AP_small", "AP_medium", "AP")


def area_band(g):
    a = g["bbox"][2] * g["bbox"][3]
    return 0 if a <= 64 else 1 if a <= 256 else 2 if a <= 1024 else 3


def usable(dets, i, g):
    b, gb = dets[i]["bbox"], g["bbox"]
    return min(b[2], b[3], gb[2], gb[3]) > 0


def shuffled(dets, matched, seed):
    """返回 (shuf_orig, shuf_centre)。尺寸误差 (log w 比, log h 比) 在组内置换。"""
    groups = defaultdict(list)
    for i, g in matched.items():
        if usable(dets, i, g):
            groups[(area_band(g), g["category_id"])].append(i)
    rng = np.random.default_rng(seed)
    orig, cen = list(dets), list(dets)
    for key in sorted(groups):
        idx = sorted(groups[key])
        err = np.array([[np.log(dets[i]["bbox"][2] / matched[i]["bbox"][2]), np.log(dets[i]["bbox"][3] / matched[i]["bbox"][3])] for i in idx])
        err = err[rng.permutation(len(idx))]
        for i, (ew, eh) in zip(idx, err):
            b, gb = dets[i]["bbox"], matched[i]["bbox"]
            w, h = float(gb[2] * np.exp(ew)), float(gb[3] * np.exp(eh))
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            gx, gy = gb[0] + gb[2] / 2, gb[1] + gb[3] / 2
            orig[i] = dict(dets[i], bbox=[cx - w / 2, cy - h / 2, w, h])
            cen[i] = dict(dets[i], bbox=[gx - w / 2, gy - h / 2, w, h])
    return orig, cen


def dependence(dets, matched):
    """各档匹配对：中心误差/sqrt(gt 面积) 与平均 |log 尺寸比| 的 Spearman 相关。"""
    per = defaultdict(list)
    for i, g in matched.items():
        if usable(dets, i, g):
            b, gb = dets[i]["bbox"], g["bbox"]
            c = np.hypot(b[0] + b[2] / 2 - gb[0] - gb[2] / 2, b[1] + b[3] / 2 - gb[1] - gb[3] / 2) / np.sqrt(gb[2] * gb[3])
            s = (abs(np.log(b[2] / gb[2])) + abs(np.log(b[3] / gb[3]))) / 2
            per[area_band(g)].append((c, s))
    out = {}
    for k, name in enumerate(("verytiny", "tiny", "small", "medium")):
        v = np.array(per.get(k, []))
        if len(v) > 2:
            r = np.argsort(np.argsort(v, axis=0, kind="mergesort"), axis=0, kind="mergesort")
            out[name] = dict(n=int(len(v)), spearman=float(np.corrcoef(r[:, 0], r[:, 1])[0, 1]))
    return out


def share(orig, centre, size, both):
    return {b: float((both[b] - centre[b] - size[b] + orig[b]) / (both[b] - orig[b])) for b in BANDS if both[b] != orig[b]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--perm-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--seed", type=int, default=0, help="run.py 约定；置换由 --perm-seeds 决定")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _, pfn, ignore, _ = DATASETS[a.dataset]
    gt = json.load(open(a.gt, encoding="utf-8"))
    dets = json.load(open(a.pred, encoding="utf-8"))
    matched = match(gt, dets, pfn().maxDets[-1])

    def ap(name, d):
        if ignore:
            d = extras.filter_ignore_regions(gt, d, 0.5)
        E = COCOEvalNP(gt, d, pfn()).evaluate()
        m = E.summarize(E.accumulate())
        del E
        gc.collect()
        print(name, {k: round(m[k], 4) for k in BANDS}, flush=True)
        return {k: float(m[k]) for k in BANDS}

    res = dict(dataset=a.dataset, gt=a.gt, gt_sha256=sha256(a.gt), pred=a.pred, pred_sha256=sha256(a.pred),
               n_matched=len(matched), perm_seeds=a.perm_seeds, dependence=dependence(dets, matched), ap={})
    res["ap"]["orig"] = ap("orig", dets)
    for key, variant in (("centre", "oracle_center"), ("size", "oracle_size"), ("both", "oracle_both")):
        res["ap"][key] = ap(key, make_variant(variant, dets, matched, None, 16.0, None, None)[0])
    A = res["ap"]
    res["I_real"] = share(A["orig"], A["centre"], A["size"], A["both"])
    res["I_shuf_by_seed"] = {}
    for s in a.perm_seeds:
        so, sc = shuffled(dets, matched, s)
        A[f"shuf_orig_{s}"] = ap(f"shuf_orig_{s}", so)
        A[f"shuf_centre_{s}"] = ap(f"shuf_centre_{s}", sc)
        del so, sc
        res["I_shuf_by_seed"][str(s)] = share(A[f"shuf_orig_{s}"], A[f"shuf_centre_{s}"], A["size"], A["both"])
    res["I_shuf"] = {b: float(np.mean([v[b] for v in res["I_shuf_by_seed"].values()])) for b in res["I_real"]}
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("I_real", res["I_real"])
    print("I_shuf", res["I_shuf"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
