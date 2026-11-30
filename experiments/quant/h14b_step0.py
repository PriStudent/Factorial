"""H14-B step 0 measurements (docs/phases/P2_H14B_resolution_signal.md section 3.1).

Not a result: just the numbers we fix before running the classifier (SNR for noise matching, in-range edge count, majority-per-edge baseline). No training.

  python -m experiments.quant.h14b_step0 \
      --dataset aitodv2 --samples-train <train_sub samples.npz> --samples-holdout <holdout samples.npz> \
      --snr-images 200 --snr-seed 0 --out {out}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.h12 import data as D  # noqa: E402


def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def xyxy(b):
    b = np.asarray(b, np.float64).reshape(-1, 4)
    return np.c_[b[:, :2], b[:, :2] + b[:, 2:]]


def lattice_targets_mask(pbox, gbox):
    """(classes (N, 4) int in {0 floor, 1 ceil, 2 keep}, in_range (N, 4) bool |p-g|<1)."""
    p, g = xyxy(pbox), xyxy(gbox)
    cand = np.stack([np.floor(p), np.ceil(p), p], -1)
    cls = np.abs(cand - g[..., None]).argmin(-1).astype(np.int64)
    inr = np.abs(p - g) < 1.0
    return cls, inr


def majority_per_edge(cls, inr):
    """Majority class per edge index on in-range samples."""
    out = np.zeros(4, np.int64)
    for e in range(4):
        v = cls[:, e][inr[:, e]]
        if len(v) == 0:
            out[e] = 0
            continue
        out[e] = np.bincount(v, minlength=3).argmax()
    return out


def majority_acc(cls, inr, maj):
    """Accuracy of per-edge majority on in-range edges; total and per edge."""
    tot = np.zeros(2, np.int64)
    per = []
    for e in range(4):
        v = cls[:, e][inr[:, e]]
        n = len(v)
        k = int((v == maj[e]).sum())
        tot += (k, n)
        per.append(dict(n=int(n), acc=float(k / n) if n else 0.0, maj=int(maj[e])))
    return float(tot[0] / max(tot[1], 1)), per, dict(n_total=int(tot[1]), n_correct=int(tot[0]))


def snr_small_boxes(dataset, split, n_images, seed, out_log):
    """For <8 px gt boxes: SNR = (p95(pixels inside box) - median(2-px ring bg)) / MAD(2-px ring bg).
    Also returns noise sigma estimate (ring MAD) so synthetic matching can use it."""
    img_dir, ann = D.split_paths(dataset, split)
    gt = json.load(open(ann, encoding="utf-8"))
    fn = D.file_names(gt)
    by_image = {}
    for a in gt["annotations"]:
        if a.get("iscrowd"):
            continue
        x, y, w, h = a["bbox"]
        if (w * h) ** 0.5 >= 8.0 or w <= 0 or h <= 0:
            continue
        by_image.setdefault(a["image_id"], []).append((x, y, w, h))
    rng = np.random.default_rng(seed)
    ids = rng.permutation(list(by_image.keys()))[:n_images]
    snrs, sigmas, sigs = [], [], []
    n_boxes = 0
    for iid in ids:
        p = os.path.join(img_dir, fn[int(iid)])
        if not os.path.exists(p):
            continue
        im = np.asarray(Image.open(p).convert("L"), np.float32)
        H, W = im.shape
        for (x, y, w, h) in by_image[iid]:
            x1, y1 = int(np.floor(x)), int(np.floor(y))
            x2, y2 = int(np.ceil(x + w)), int(np.ceil(y + h))
            if x1 < 2 or y1 < 2 or x2 > W - 2 or y2 > H - 2:
                continue
            inside = im[y1:y2, x1:x2]
            if inside.size == 0:
                continue
            ring_outer = im[max(0, y1 - 2):min(H, y2 + 2), max(0, x1 - 2):min(W, x2 + 2)].copy()
            iy1 = y1 - max(0, y1 - 2)
            ix1 = x1 - max(0, x1 - 2)
            ring_outer[iy1:iy1 + (y2 - y1), ix1:ix1 + (x2 - x1)] = np.nan
            ring = ring_outer[~np.isnan(ring_outer)]
            if ring.size < 8:
                continue
            bg_med = np.median(ring)
            bg_mad = np.median(np.abs(ring - bg_med)) * 1.4826
            sig_p95 = np.percentile(inside, 95)
            if bg_mad < 1e-6:
                continue
            snrs.append(float((sig_p95 - bg_med) / bg_mad))
            sigmas.append(float(bg_mad))
            sigs.append(float(sig_p95 - bg_med))
            n_boxes += 1
    out_log(f"snr: {n_boxes} boxes over {len(ids)} images")
    if not snrs:
        return dict(n_boxes=0)
    return dict(
        n_boxes=int(n_boxes),
        n_images=int(len(ids)),
        snr_median=float(np.median(snrs)),
        snr_p25=float(np.percentile(snrs, 25)),
        snr_p75=float(np.percentile(snrs, 75)),
        sigma_median=float(np.median(sigmas)),
        sigma_p25=float(np.percentile(sigmas, 25)),
        sigma_p75=float(np.percentile(sigmas, 75)),
        signal_median=float(np.median(sigs)),
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aitodv2")
    ap.add_argument("--samples-train", required=True)
    ap.add_argument("--samples-holdout", required=True)
    ap.add_argument("--snr-split", default="train_sub")
    ap.add_argument("--snr-images", type=int, default=200)
    ap.add_argument("--snr-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    log = lambda m: print(m, flush=True)  # noqa: E731

    tr = D.load_samples(a.samples_train)
    ho = D.load_samples(a.samples_holdout)

    cls_tr, inr_tr = lattice_targets_mask(tr["pbox"], tr["gbox"])
    cls_ho, inr_ho = lattice_targets_mask(ho["pbox"], ho["gbox"])

    w_tr, h_tr = tr["gbox"][:, 2], tr["gbox"][:, 3]
    scale_tr = np.sqrt(w_tr * h_tr)
    small_tr = scale_tr < 16
    vt_tr = scale_tr < 8
    w_ho, h_ho = ho["gbox"][:, 2], ho["gbox"][:, 3]
    scale_ho = np.sqrt(w_ho * h_ho)
    small_ho = scale_ho < 16

    maj_small = majority_per_edge(cls_tr[small_tr], inr_tr[small_tr])
    maj_vt = majority_per_edge(cls_tr[vt_tr], inr_tr[vt_tr])

    acc_ho_all, acc_ho_per, acc_ho_count = majority_acc(cls_ho[small_ho], inr_ho[small_ho], maj_small)

    res = dict(
        dataset=a.dataset,
        samples_train=a.samples_train,
        samples_train_sha256=sha256(a.samples_train),
        samples_holdout=a.samples_holdout,
        samples_holdout_sha256=sha256(a.samples_holdout),
        counts=dict(
            n_total_train=int(len(tr["image_id"])),
            n_small_train=int(small_tr.sum()),
            n_vt_train=int(vt_tr.sum()),
            n_total_holdout=int(len(ho["image_id"])),
            n_small_holdout=int(small_ho.sum()),
            n_edges_small_train=int(small_tr.sum() * 4),
            n_edges_small_train_inrange=int(inr_tr[small_tr].sum()),
            n_edges_small_holdout_inrange=int(inr_ho[small_ho].sum()),
            frac_inrange_small_train=float(inr_tr[small_tr].mean()),
            frac_inrange_small_holdout=float(inr_ho[small_ho].mean()),
        ),
        majority_per_edge_small=[int(m) for m in maj_small],
        majority_per_edge_vt=[int(m) for m in maj_vt],
        majority_acc_holdout=dict(all=float(acc_ho_all), per_edge=acc_ho_per, **acc_ho_count),
        target_freq_train_small=[float((cls_tr[small_tr][inr_tr[small_tr]] == c).mean()) for c in range(3)],
        snr=snr_small_boxes(a.dataset, a.snr_split, a.snr_images, a.snr_seed, log),
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log(json.dumps({k: v for k, v in res.items() if k != "snr"}, ensure_ascii=False)[:600])
    log("snr: " + json.dumps(res["snr"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
