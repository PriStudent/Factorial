"""H14-B section 14: score the shift-sign transfer rule on real (unperturbed) boxes against no-image controls.

Rule (fixed in docs/phases/P2_H14B_resolution_signal.md section 14): shift model output 1 -> floor (0), output 0 -> ceil (1),
output 2 -> counted wrong. Metric: pooled edge accuracy difference; CI: image-cluster bootstrap of the ratio of sums.

  python -m experiments.quant.h14b_rule_score --samples <holdout samples.npz> --train-samples <train samples.npz> \\
      --pred-shift <pred_classes.npy> --pred-control <pred_classes_val.npy> --out {out}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.h12 import data as D  # noqa: E402
from experiments.quant.h14b_step0 import lattice_targets_mask, majority_per_edge  # noqa: E402

MAX_SIDE = 16.0
BANDS = {"all_lt16": (0.0, 16.0), "verytiny": (0.0, 8.0), "tiny": (8.0, 16.0)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rule_from_shift(k):
    """shift-sign output -> lattice class; -1 never matches a target."""
    return np.where(k == 1, 0, np.where(k == 0, 1, -1))


def side(gbox):
    return np.sqrt(gbox[:, 2] * gbox[:, 3])


def cluster_diff(hit_a, hit_b, mask, image_id, n_boot=2000, seed=0):
    """Pooled accuracy of a and b on masked edges, their difference and an image-cluster bootstrap 95% CI."""
    _, inv = np.unique(image_id, return_inverse=True)
    n_img = int(inv.max()) + 1
    per = lambda x: np.bincount(inv, weights=(x & mask).sum(1).astype(np.float64), minlength=n_img)  # noqa: E731
    a, b = per(hit_a), per(hit_b)
    n = np.bincount(inv, weights=mask.sum(1).astype(np.float64), minlength=n_img)
    a, b, n = a[n > 0], b[n > 0], n[n > 0]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, len(n), len(n))
        stats[i] = (a[j].sum() - b[j].sum()) / n[j].sum()
    return dict(acc_a=float(a.sum() / n.sum()), acc_b=float(b.sum() / n.sum()),
                delta=float((a.sum() - b.sum()) / n.sum()),
                ci95=[float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))],
                n_edges=int(n.sum()), n_images=int(len(n)))


def score(val, train, k_shift, k_control, n_boot=2000, seed=0):
    cls, inr = lattice_targets_mask(val["pbox"], val["gbox"])
    cls_tr, inr_tr = lattice_targets_mask(train["pbox"], train["gbox"])
    small_tr = side(train["gbox"]) < MAX_SIDE
    maj = majority_per_edge(cls_tr[small_tr], inr_tr[small_tr])
    hit_rule = rule_from_shift(k_shift) == cls
    hit_box = k_control == cls
    hit_maj = cls == maj[None, :]
    out = {}
    for name, (lo, hi) in BANDS.items():
        s = side(val["gbox"])
        mask = inr & ((s >= lo) & (s < hi))[:, None]
        out[name] = dict(vs_box=cluster_diff(hit_rule, hit_box, mask, val["image_id"], n_boot, seed),
                         vs_majority=cluster_diff(hit_rule, hit_maj, mask, val["image_id"], n_boot, seed))
    return dict(bands=out, majority_per_edge=[int(m) for m in maj], n_pred_class2=int((k_shift == 2).sum()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--train-samples", required=True)
    ap.add_argument("--pred-shift", required=True)
    ap.add_argument("--pred-control", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    val, train = D.load_samples(a.samples), D.load_samples(a.train_samples)
    k_shift, k_control = np.load(a.pred_shift), np.load(a.pred_control)
    n = len(val["image_id"])
    if k_shift.shape != (n, 4) or k_control.shape != (n, 4):
        sys.exit(f"prediction shape mismatch: samples {n}, shift {k_shift.shape}, control {k_control.shape}")
    res = dict(samples=a.samples, samples_sha256=sha256(a.samples), train_samples=a.train_samples,
               train_samples_sha256=sha256(a.train_samples), pred_shift=a.pred_shift,
               pred_shift_sha256=sha256(a.pred_shift), pred_control=a.pred_control,
               pred_control_sha256=sha256(a.pred_control), n_boot=a.n_boot, seed=a.seed,
               **score(val, train, k_shift, k_control, a.n_boot, a.seed))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["bands"]["all_lt16"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
