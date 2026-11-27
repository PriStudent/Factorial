"""H14: decode small boxes from the detector's own per-edge integer-cell probabilities (lattice_export: lat_base, lat_mass).

mode cell:  each edge -> the integer cell with the largest mass, if that mass >= tau (and the edge is in [base, base+3]);
            otherwise the continuous mean is kept. tau = 0 snaps every exported edge.
Report (with --gt-split): on matched small predictions (experiments.diag_size_center.match, as in H9/H12), for edges whose label is
floor(m) or ceil(m) of the continuous mean m: P(argmax cell == label) vs P(round(m) == label) on the same edges
(label comparison within 1e-6: the annotation json carries float noise). AP comes only from eval.evaluate on --out-pred.

  python -m experiments.quant.lattice_decode --pred P.json --tau 0 --gt-split holdout --seed 0 --out-pred {run_dir}/cell.json --out {out}"""
from __future__ import annotations

import argparse
import json

import numpy as np

from eval.np_cocoeval import params_aitod
from experiments.h12 import data as D
from experiments.diag_size_center import match


def xyxy(b):
    b = np.asarray(b, np.float64).reshape(-1, 4)
    return np.c_[b[:, :2], b[:, :2] + b[:, 2:]]


def cell_decode(m_xyxy, base, mass, tau):
    """m (N, 4) continuous edges, base (N, 4) int, mass (N, 4, 4) -> (N, 4) decoded edges, (N, 4) snapped mask"""
    k = mass.argmax(-1)
    top = np.take_along_axis(mass, k[..., None], -1)[..., 0]
    snap = top >= tau
    q = np.where(snap, base + k, m_xyxy).astype(np.float64)
    q[:, 2] = np.maximum(q[:, 2], q[:, 0] + 1e-3)
    q[:, 3] = np.maximum(q[:, 3], q[:, 1] + 1e-3)
    return q, snap


def accuracy(m, base, mass, g):
    near = np.abs(m - g) < 1
    lab_cell = np.round(g - base).astype(int)
    ok_cell = (lab_cell >= 0) & (lab_cell < 4)
    k = mass.argmax(-1)
    hit_cell = (k == lab_cell) & ok_cell
    hit_round = np.abs(np.round(m) - g) < 1e-6
    top = mass.max(-1)
    by = []
    for lo, hi in ((0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
        s = near & (top >= lo) & (top < hi)
        by.append(dict(top_lo=lo, top_hi=hi, n=int(s.sum()), acc_cell=float(hit_cell[s].mean()) if s.any() else None,
                       acc_round=float(hit_round[s].mean()) if s.any() else None))
    return dict(n_edges_near=int(near.sum()), acc_cell=float(hit_cell[near].mean()), acc_round=float(hit_round[near].mean()),
                frac_cell_differs_from_round=float(((base + k) != np.round(m))[near].mean()), by_top_mass=by)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--gt-split", help="report label accuracy on this split (holdout); never used for decoding")
    ap.add_argument("--dataset", default="aitodv2")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    ap.add_argument("--out-pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dets = json.load(open(a.pred, encoding="utf-8"))
    idx = [i for i, d in enumerate(dets) if "lat_base" in d]
    m = xyxy([dets[i]["bbox"] for i in idx])
    base = np.array([dets[i]["lat_base"] for i in idx], np.int64)
    mass = np.array([dets[i]["lat_mass"] for i in idx], np.float64)
    q, snap = cell_decode(m, base, mass, a.tau)
    res = dict(pred=a.pred, tau=a.tau, n_dets=len(dets), n_with_lattice=len(idx), frac_edges_snapped=float(snap.mean()),
               mean_top_mass=float(mass.max(-1).mean()), mean_mass_in_4_cells=float(mass.sum(-1).mean()))
    if a.gt_split:
        _, ann = D.split_paths(a.dataset, a.gt_split)
        gt = json.load(open(ann, encoding="utf-8"))
        mt = match(gt, dets, params_aitod().maxDets[-1])   # same matching as H9/H12 (IoU >= 0.1, one-to-one, by score)
        rows = [j for j, i in enumerate(idx) if i in mt]
        g = xyxy([mt[idx[j]]["bbox"] for j in rows])
        res["accuracy"] = accuracy(m[rows], base[rows], mass[rows], g)
        res["accuracy"]["n_boxes"] = len(rows)
    for j, i in enumerate(idx):
        dets[i] = {k: v for k, v in dets[i].items() if k not in ("lat_base", "lat_mass")}
        dets[i]["bbox"] = [float(q[j, 0]), float(q[j, 1]), float(q[j, 2] - q[j, 0]), float(q[j, 3] - q[j, 1])]
    for d in dets:
        d.pop("lat_base", None)
        d.pop("lat_mass", None)
    json.dump(dets, open(a.out_pred, "w", encoding="utf-8"))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "accuracy"}), json.dumps(res.get("accuracy", {}).get("acc_cell")),
          json.dumps(res.get("accuracy", {}).get("acc_round")))


if __name__ == "__main__":
    main()
