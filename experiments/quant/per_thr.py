"""Diagnostic: AP at each IoU threshold (0.50:0.05:0.95) for every AI-TOD size band, from eval/'s COCOEvalNP
(same matching and accumulation as `eval.evaluate`; this only reads precision[t, :, :, a, maxDets=1500] per threshold).
Used to see at which thresholds a prediction change gains or loses AP.

  python -m experiments.quant.per_thr --dataset holdout_aitodv2 --pred P.json --seed 0 --out {out}"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from eval.evaluate import DATASETS, ROOT
from eval.np_cocoeval import COCOEvalNP


def ap_per_threshold(acc, params):
    """precision (T, R, K, A, M) -> {band: [AP at each IoU threshold]}; -1 entries (no gt) excluded as in summarize."""
    p = acc["precision"][..., -1]  # last maxDets (1500)
    out = {}
    for a, lbl in enumerate(params.areaRngLbl):
        row = []
        for t in range(p.shape[0]):
            s = p[t, :, :, a]
            s = s[s > -1]
            row.append(float(s.mean()) if s.size else float("nan"))
        out[lbl] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gt_rel, pfn, ignore, _ = DATASETS[a.dataset]
    assert not ignore, "datasets with ignore regions are not supported here"
    gt = json.load(open(os.path.join(os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data")), gt_rel), encoding="utf-8"))
    dets = json.load(open(a.pred, encoding="utf-8"))
    params = pfn()
    E = COCOEvalNP(gt, dets, params).evaluate()
    acc = E.accumulate()
    res = dict(dataset=a.dataset, pred=a.pred, iou_thrs=[float(x) for x in params.iouThrs],
               ap_per_threshold=ap_per_threshold(acc, params), metrics=E.summarize(acc))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res["ap_per_threshold"]))


if __name__ == "__main__":
    main()
