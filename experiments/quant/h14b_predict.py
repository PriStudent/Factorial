"""H14-B: apply a trained classifier (h14b_train classifier.pt) to a samples file, without retraining (B3 test, one shot).

Writes pred_classes.npy next to --out and reports in-range accuracy. Weights, samples and images are recorded by sha256.

  python -m experiments.quant.h14b_predict --weights outputs/<run>/classifier.pt --samples <test samples.npz> \\
      --img-dir <test images> --ann-json <test.json> [--backbone-ckpt <ckpt> for feat] --out {out}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.h12 import data as D  # noqa: E402
from experiments.quant.h14b_train import acc_in_range, load_backbone, make_model, predict, sha256  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--ann-json", required=True)
    ap.add_argument("--backbone-ckpt", default=None)
    ap.add_argument("--batch-images", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    model = make_model(ck["arm"], ck["c"], ck["n_cls"])
    model.load_state_dict(ck["state_dict"])
    backbone = None
    if ck["arm"] in ("feat", "comb"):
        if not a.backbone_ckpt:
            sys.exit(f"{ck['arm']} classifier needs --backbone-ckpt")
        backbone = load_backbone(a.backbone_ckpt, device)
    s = D.load_samples(a.samples)
    fn = D.file_names(json.load(open(a.ann_json, encoding="utf-8")))
    ids, _ = D.group_by_image(s["image_id"])
    paths = [os.path.join(a.img_dir, fn[int(i)]) for i in ids]
    k = predict(model, s, paths, device=device, batch_images=a.batch_images, amp=not a.no_amp, workers=a.workers,
                backbone=backbone)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    np.save(os.path.join(out_dir, "pred_classes.npy"), k)
    res = dict(arm=ck["arm"], weights=a.weights, weights_sha256=sha256(a.weights), samples=a.samples,
               samples_sha256=sha256(a.samples), ann_json=a.ann_json, backbone_ckpt=a.backbone_ckpt,
               n_samples=int(len(s["image_id"])), pred_classes_sha256=hashlib.sha256(k.tobytes()).hexdigest(),
               accuracy=acc_in_range(k, s))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["accuracy"]["all"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
