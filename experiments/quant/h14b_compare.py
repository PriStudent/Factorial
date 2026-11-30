"""H14-B pair compare: load two classifiers' per-sample predictions and run paired bootstrap on in-range accuracy.

  python -m experiments.quant.h14b_compare --pred-a <dir>/pred_classes_val.npy --pred-b <dir>/pred_classes_val.npy \
      --val-samples <dir>/samples.npz --name-a head --name-b box --n-boot 500 --seed 0 --out {out}
"""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.quant.h14b_train import paired_delta_ci
from experiments.h12 import data as D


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
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    k_a = np.load(a.pred_a); k_b = np.load(a.pred_b)
    val = D.load_samples(a.val_samples)
    r = paired_delta_ci(k_a, k_b, val, n_boot=a.n_boot, seed=a.seed)
    out = dict(
        pred_a=a.pred_a, pred_b=a.pred_b, pred_a_sha256=sha256(a.pred_a), pred_b_sha256=sha256(a.pred_b),
        val_samples=a.val_samples, val_samples_sha256=sha256(a.val_samples),
        name_a=a.name_a, name_b=a.name_b, n_boot=a.n_boot, seed=a.seed,
        comparison=dict(delta=r["delta"], ci95=r["ci95"], ci_excludes_0=r["ci_excludes_0"],
                        n_images=r["n_images"]),
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["comparison"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
