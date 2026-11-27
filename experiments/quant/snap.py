"""Quantization probe: AI-TOD-v2 boxes are integer pixel coordinates (x, y, w, h integers in > 99.99% of test boxes).
If a detector's continuous box is within half a pixel of the labelled edges, rounding its edges to the pixel grid reproduces
the label exactly. This script rounds the edges of a COCO-results prediction file and writes a new prediction file; AP comes
only from `python -m eval.evaluate` on the output (rule 10). Exploratory (holdout only) until a hypothesis is pre-registered.

  python -m experiments.quant.snap --pred P.json --mode edges --max-side 16 --out-pred {run_dir}/snapped.json --seed 0 --out {out}

mode: edges = round x1, y1, x2, y2 independently; size = keep the centre, round w and h; centre = keep w and h, move the box so
that x1, y1 are integers (centre on the integer grid shifted by w/2). Only boxes with sqrt(w*h) < max-side are changed
(max-side 0 = all). Width/height are kept >= 1 pixel."""
from __future__ import annotations

import argparse
import json

import numpy as np


def snap_boxes(xywh: np.ndarray, mode: str, max_side: float) -> tuple[np.ndarray, np.ndarray]:
    """xywh (N, 4) float -> (snapped (N, 4), changed mask). Pure function, no I/O."""
    b = np.asarray(xywh, float).copy()
    sel = np.ones(len(b), bool) if max_side <= 0 else np.sqrt(np.clip(b[:, 2] * b[:, 3], 0, None)) < max_side
    x1, y1, w, h = b[sel, 0], b[sel, 1], b[sel, 2], b[sel, 3]
    if mode == "edges":
        X1, Y1 = np.round(x1), np.round(y1)
        X2, Y2 = np.maximum(np.round(x1 + w), X1 + 1), np.maximum(np.round(y1 + h), Y1 + 1)
        out = np.stack([X1, Y1, X2 - X1, Y2 - Y1], 1)
    elif mode == "size":
        cx, cy = x1 + w / 2, y1 + h / 2
        W, H = np.maximum(np.round(w), 1), np.maximum(np.round(h), 1)
        out = np.stack([cx - W / 2, cy - H / 2, W, H], 1)
    elif mode == "centre":
        out = np.stack([np.round(x1), np.round(y1), w, h], 1)
    else:
        raise ValueError(mode)
    b[sel] = out
    return b, sel


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--mode", choices=["edges", "size", "centre"], default="edges")
    p.add_argument("--max-side", type=float, default=16.0)
    p.add_argument("--out-pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0, help="unused (deterministic); required by the experiment rules")
    a = p.parse_args(argv)
    dets = json.load(open(a.pred, encoding="utf-8"))
    xywh = np.array([d["bbox"] for d in dets], float).reshape(-1, 4)
    new, sel = snap_boxes(xywh, a.mode, a.max_side)
    moved = np.abs(new - xywh)[sel]
    for d, bb in zip(dets, new.tolist()):
        d["bbox"] = bb
    json.dump(dets, open(a.out_pred, "w", encoding="utf-8"))
    stats = dict(pred=a.pred, mode=a.mode, max_side=a.max_side, out_pred=a.out_pred, n_dets=len(dets), n_changed=int(sel.sum()),
                 mean_abs_change=moved.mean(0).tolist() if len(moved) else [0, 0, 0, 0])
    json.dump(stats, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
