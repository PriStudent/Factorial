"""H14 diagnostic: does the detector know which integer the label edge is?
Matched small predictions (experiments.h12.build_samples.build: same matching as H9/H12, sqrt(w*h) < 16 px, IoU >= 0.1).
Per edge e (x1, y1, x2, y2) with |p_e - g_e| < 1 (the label is floor(p_e) or ceil(p_e)):
  rounding accuracy = P(round(p_e) == g_e); 0.5 = no sub-pixel information about the label, 1 = full.
Also: fraction of edges with |p - g| < 0.5 / < 1, and the accuracy binned by the distance of p_e to the nearest integer
(confident = close to an integer). Reported overall and per gt size band (verytiny < 8, tiny 8-16, small 16-32 px side).

  python -m experiments.quant.rounding_acc --dataset aitodv2 --split holdout --pred P.json --seed 0 --out {out}"""
from __future__ import annotations

import argparse
import json

import numpy as np

from eval.np_cocoeval import params_aitod
from experiments.h12 import data as D
from experiments.h12.build_samples import build

BANDS = (("verytiny", 0, 8), ("tiny", 8, 16), ("small", 16, 32), ("medium", 32, 1e9))
DIST_BINS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def xyxy(b):
    b = np.asarray(b, np.float64).reshape(-1, 4)
    return np.c_[b[:, :2], b[:, :2] + b[:, 2:]]


def summarize(p, g):
    """p, g (N, 4) xyxy -> dict"""
    d = np.abs(p - g)
    near = d < 1
    hit = np.abs(np.round(p) - g) < 1e-6  # labels carry float noise (e.g. 65.99999999999999); exact == undercounts (fixed 2026-11-27, runs P2-H14-20261127-1025*/1026*/1027* used ==)
    dist = np.abs(p - np.round(p))  # 0 = on the grid, 0.5 = halfway
    out = dict(n_boxes=int(len(p)), n_edges=int(p.size), frac_edges_within_half=float((d < 0.5).mean()) if p.size else None,
               frac_edges_within_one=float(near.mean()) if p.size else None,
               rounding_acc=float(hit[near].mean()) if near.any() else None, n_edges_within_one=int(near.sum()),
               rounding_acc_per_edge=[float(hit[:, e][near[:, e]].mean()) if near[:, e].any() else None for e in range(4)],
               ceil_frac_of_labels_per_edge=[float((g[:, e] > p[:, e] + 1e-6)[near[:, e]].mean()) if near[:, e].any() else None for e in range(4)])
    by = []
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        m = near & (dist >= lo) & (dist < hi + (1e-9 if hi == 0.5 else 0))
        by.append(dict(dist_lo=lo, dist_hi=hi, n=int(m.sum()), acc=float(hit[m].mean()) if m.any() else None))
    out["acc_by_distance_to_grid"] = by
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aitodv2")
    ap.add_argument("--split", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _, ann = D.split_paths(a.dataset, a.split)
    gt = json.load(open(ann, encoding="utf-8"))
    dets = json.load(open(a.pred, encoding="utf-8"))
    s, _ = build(gt, dets, params_aitod().maxDets[-1])
    p, g = xyxy(s["pbox"]), xyxy(s["gbox"])
    side = np.sqrt(s["gbox"][:, 2] * s["gbox"][:, 3])
    res = dict(dataset=a.dataset, split=a.split, pred=a.pred, all=summarize(p, g), bands={})
    for name, lo, hi in BANDS:
        m = (side >= lo) & (side < hi)
        if m.any():
            res["bands"][name] = summarize(p[m], g[m])
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(dict(all=res["all"]["rounding_acc"], **{k: v["rounding_acc"] for k, v in res["bands"].items()})))


if __name__ == "__main__":
    main()
