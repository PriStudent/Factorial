"""H14 decoding probe: choose the output box of each small prediction with the integer pixel grid of the labels in mind.
Post-processing of a COCO-results file (no training); AP comes only from `python -m eval.evaluate` on the output (rule 10).

Modes (only boxes with sqrt(w*h) < max-side are changed):
  selective  round an edge to the nearest integer only if it is within delta of it (delta = 0.5 is plain rounding).
  bayes      model the unknown integer label as L = round(p + sigma * z), z ~ N(0, I) per edge (x1, y1, x2, y2) of the
             prediction p; among the 3^4 = 81 candidates that take each edge as floor / ceil / continuous value, pick the one
             with the largest Monte-Carlo estimate of mean_t P(IoU(candidate, L) >= t), t in 0.50:0.05:0.95 (the quantity a
             true positive contributes to AP@[.5:.95]). Labels keep x2 >= x1 + 1, y2 >= y1 + 1. Deterministic given --seed.

  python -m experiments.quant.decode --pred P.json --mode bayes --sigma 0.5 --n-mc 32 --seed 0 --out-pred {run_dir}/decoded.json --out {out}
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

THRS = np.linspace(0.5, 0.95, 10)
CHOICES = np.array(list(itertools.product(range(3), repeat=4)))  # (81, 4): 0 floor, 1 ceil, 2 continuous


def to_xyxy(b):
    return np.c_[b[:, :2], b[:, :2] + b[:, 2:]]


def to_xywh(b):
    return np.c_[b[:, :2], b[:, 2:] - b[:, :2]]


def iou_xyxy(a, b):
    """a, b broadcastable (..., 4) -> (...)"""
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return inter / np.maximum(ua, 1e-12)


def selective(p_xyxy, delta):
    r = np.round(p_xyxy)
    out = np.where(np.abs(p_xyxy - r) <= delta, r, p_xyxy)
    out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 1e-3)
    out[:, 3] = np.maximum(out[:, 3], out[:, 1] + 1e-3)
    return out


def sample_labels(p_xyxy, sigma, n_mc, rng):
    L = np.round(p_xyxy[:, None, :] + sigma * rng.standard_normal((len(p_xyxy), n_mc, 4)))
    L[..., 2] = np.maximum(L[..., 2], L[..., 0] + 1)
    L[..., 3] = np.maximum(L[..., 3], L[..., 1] + 1)
    return L


def candidates(p_xyxy):
    opts = np.stack([np.floor(p_xyxy), np.ceil(p_xyxy), p_xyxy], -1)  # (N, 4, 3)
    C = np.take_along_axis(opts[:, None, :, :], CHOICES[None, :, :, None], axis=-1)[..., 0]  # (N, 81, 4)
    bad = (C[..., 2] <= C[..., 0]) | (C[..., 3] <= C[..., 1])
    return C, bad


def expected_hits(C, L):
    """C (N, K, 4), L (N, S, 4) -> (N, K) Monte-Carlo mean over S of mean_t 1[IoU >= t]"""
    iou = iou_xyxy(C[:, :, None, :], L[:, None, :, :])  # (N, K, S)
    return (iou[..., None] >= THRS).mean(-1).mean(-1)


def bayes(p_xyxy, sigma, n_mc, rng, chunk=4000):
    out = p_xyxy.copy()
    for s in range(0, len(p_xyxy), chunk):
        p = p_xyxy[s:s + chunk]
        L = sample_labels(p, sigma, n_mc, rng)
        C, bad = candidates(p)
        score = expected_hits(C, L)
        score[bad] = -1
        out[s:s + chunk] = C[np.arange(len(p)), score.argmax(1)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--mode", choices=["selective", "bayes"], required=True)
    ap.add_argument("--delta", type=float, default=0.25)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--n-mc", type=int, default=32)
    ap.add_argument("--max-side", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    dets = json.load(open(a.pred, encoding="utf-8"))
    xywh = np.array([d["bbox"] for d in dets], float).reshape(-1, 4)
    sel = np.sqrt(np.clip(xywh[:, 2] * xywh[:, 3], 0, None)) < a.max_side if a.max_side > 0 else np.ones(len(xywh), bool)
    p = to_xyxy(xywh[sel])
    q = selective(p, a.delta) if a.mode == "selective" else bayes(p, a.sigma, a.n_mc, rng)
    new = xywh.copy()
    new[sel] = to_xywh(q)
    for d, bb in zip(dets, new.tolist()):
        d["bbox"] = bb
    json.dump(dets, open(a.out_pred, "w", encoding="utf-8"))
    ch = np.abs(q - p)
    stats = dict(pred=a.pred, mode=a.mode, delta=a.delta, sigma=a.sigma, n_mc=a.n_mc, max_side=a.max_side, seed=a.seed,
                 out_pred=a.out_pred, n_dets=len(dets), n_considered=int(sel.sum()),
                 frac_edges_changed=float((ch > 1e-9).mean()) if len(ch) else 0.0,
                 frac_edges_integer=float((np.abs(q - np.round(q)) < 1e-9).mean()) if len(q) else 0.0)
    json.dump(stats, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
