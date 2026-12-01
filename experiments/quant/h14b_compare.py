"""H14-B pair compare: load two classifiers' per-sample predictions and run paired bootstrap on in-range accuracy.

  python -m experiments.quant.h14b_compare --pred-a <dir>/pred_classes_val.npy --pred-b <dir>/pred_classes_val.npy \
      --val-samples <dir>/samples.npz --name-a head --name-b box --n-boot 500 --seed 0 --out {out}
"""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.quant.h14b_train import masked_targets, paired_delta_ci, perturb_center
from experiments.h12 import data as D
from experiments.quant.h14c_provenance import edge_keep_mask


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-a", required=True)
    ap.add_argument("--pred-b", required=True)
    ap.add_argument("--val-samples", required=True)
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=float, default=None,
                    help="keep only samples whose gt sqrt(w*h) < this (prereg: 16 px); None = all")
    ap.add_argument("--perturb-center", type=float, default=0.0, help="must match the classifiers' val shift (h14b_train)")
    ap.add_argument("--perturb-seed", type=int, default=101, help="val shift seed = h14b_train --perturb-seed + 1")
    ap.add_argument("--target", default="lattice", choices=("lattice", "shift-sign"))
    ap.add_argument("--edge-subset", default="all", choices=("all", "clean", "touched", "nonlattice", "lattice"),
                    help="addendum section 12: score only this edge subset (needs --val-ann-json)")
    ap.add_argument("--val-ann-json", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    k_a = np.load(a.pred_a); k_b = np.load(a.pred_b)
    val = perturb_center(D.load_samples(a.val_samples), a.perturb_center, a.perturb_seed, a.target == "shift-sign")
    n_all = len(val["image_id"])
    if a.edge_subset != "all":
        if not a.val_ann_json:
            sys.exit("--edge-subset needs --val-ann-json")
        fn = D.file_names(json.load(open(a.val_ann_json, encoding="utf-8")))
        val = dict(val, edge_keep=edge_keep_mask(val["image_id"], fn, a.edge_subset))
    if a.max_side is not None:
        keep = np.sqrt(val["gbox"][:, 2] * val["gbox"][:, 3]) < a.max_side
        val = {k: v[keep] for k, v in val.items()}
        k_a, k_b = k_a[keep], k_b[keep]
    r = paired_delta_ci(k_a, k_b, val, n_boot=a.n_boot, seed=a.seed)
    t, inr = masked_targets(val)
    acc = lambda k: float(((k == t) & inr).sum() / max(inr.sum(), 1))
    out = dict(
        pred_a=a.pred_a, pred_b=a.pred_b, pred_a_sha256=sha256(a.pred_a), pred_b_sha256=sha256(a.pred_b),
        val_samples=a.val_samples, val_samples_sha256=sha256(a.val_samples),
        name_a=a.name_a, name_b=a.name_b, n_boot=a.n_boot, seed=a.seed,
        max_side=a.max_side, perturb_center=a.perturb_center, perturb_seed=a.perturb_seed, target=a.target, edge_subset=a.edge_subset, n_samples_all=int(n_all), n_samples_kept=int(len(val["image_id"])),
        n_inrange_edges=int(inr.sum()), acc_a=acc(k_a), acc_b=acc(k_b),
        comparison=dict(delta=r["delta"], ci95=r["ci95"], ci_excludes_0=r["ci_excludes_0"],
                        n_images=r["n_images"]),
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["comparison"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
