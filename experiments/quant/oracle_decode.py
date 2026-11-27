"""H14 ceiling of lattice decoding (diagnostic, uses ground truth; never a method result).
For every small prediction (sqrt(w*h) < max-side), find the same-class gt box in the same image with the largest IoU; if that
IoU >= min-iou, replace the prediction by the candidate among the 81 floor/ceil/continuous edge choices (experiments.quant.decode)
with the largest mean_t 1[IoU(candidate, gt) >= t] (ties keep the continuous box). Other predictions are unchanged.
The AP of the output (via `python -m eval.evaluate`) bounds what any decoder restricted to these candidates can reach for the
detector's current boxes and scores.

  python -m experiments.quant.oracle_decode --dataset holdout_aitodv2 --pred P.json --seed 0 --out-pred {run_dir}/oracle.json --out {out}"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from eval.evaluate import DATASETS, ROOT
from experiments.quant.decode import THRS, candidates, iou_xyxy, to_xyxy, to_xywh


def oracle_choose(p_xyxy, g_xyxy):
    """p, g (N, 4) matched pairs -> (N, 4) best candidate per pair; continuous box kept on ties."""
    C, bad = candidates(p_xyxy)
    hits = (iou_xyxy(C, g_xyxy[:, None, :])[..., None] >= THRS).mean(-1)  # (N, 81)
    hits[bad] = -1
    cont = (iou_xyxy(p_xyxy, g_xyxy)[:, None] >= THRS).mean(-1)
    best = hits.argmax(1)
    keep = hits[np.arange(len(p_xyxy)), best] <= cont + 1e-12
    out = C[np.arange(len(p_xyxy)), best]
    out[keep] = p_xyxy[keep]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--max-side", type=float, default=16.0)
    ap.add_argument("--min-iou", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    ap.add_argument("--out-pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gt_rel = DATASETS[a.dataset][0]
    gt = json.load(open(os.path.join(os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data")), gt_rel), encoding="utf-8"))
    G = defaultdict(list)
    for g in gt["annotations"]:
        if not g.get("iscrowd", 0):
            G[g["image_id"], g["category_id"]].append(g["bbox"])
    G = {k: to_xyxy(np.array(v, float)) for k, v in G.items()}
    dets = json.load(open(a.pred, encoding="utf-8"))
    groups = defaultdict(list)
    for i, d in enumerate(dets):
        w, h = d["bbox"][2], d["bbox"][3]
        if w > 0 and h > 0 and np.sqrt(w * h) < a.max_side:
            groups[d["image_id"], d["category_id"]].append(i)
    n_changed = n_matched = 0
    for key, idx in groups.items():
        if key not in G:
            continue
        P = to_xyxy(np.array([dets[i]["bbox"] for i in idx], float))
        iou = iou_xyxy(P[:, None, :], G[key][None, :, :])
        j = iou.argmax(1)
        m = iou[np.arange(len(P)), j] >= a.min_iou
        if not m.any():
            continue
        Q = oracle_choose(P[m], G[key][j[m]])
        n_matched += int(m.sum())
        n_changed += int((np.abs(Q - P[m]) > 1e-9).any(1).sum())
        for i, b in zip(np.array(idx)[m], to_xywh(Q).tolist()):
            dets[i]["bbox"] = b
    json.dump(dets, open(a.out_pred, "w", encoding="utf-8"))
    stats = dict(pred=a.pred, max_side=a.max_side, min_iou=a.min_iou, n_dets=len(dets), n_matched=n_matched, n_changed=n_changed)
    json.dump(stats, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
