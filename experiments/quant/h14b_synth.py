"""H14-B synthetic sample generator (docs/phases/P2_H14B_resolution_signal.md section 2.1).

Produces a minimal COCO-shaped synthetic dataset that H14-B's head-arm classifier can train on:
  - <out-dir>/images/*.png  (grayscale 800x800, uint8)
  - <out-dir>/annotations.json  (COCO-style integer-rounded bboxes)
  - <out-dir>/samples.npz  (image_id, category_id, score, pbox, gbox) same keys as experiments.h12.data
  - <out-dir>/meta.json  (config, sha256 of outputs, synthetic SNR stats)

Rendering: continuous (cx, cy) with w, h uniform in [MIN_WH, MAX_WH]; core_np.psf.render with sigma=1.0 and amplitude A sampled so the per-image intensity matches the AI-TOD-v2 <8 px median signal; additive Gaussian noise with sigma = NOISE * A (NOISE=0 is clean; NOISE calibrated so SNR ~ target).

Predictions: gt integer-rounded box + Gaussian noise (sigma_center=0.5, sigma_edge=0.3). Only in-range edges (|p-g|<1) are of interest to H14-B's classifier target.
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
from geophys.core_np import psf as P  # noqa: E402


MIN_WH, MAX_WH = 3.0, 8.0            # continuous width/height of synthetic sources
PSF_SIGMA = 1.0                      # match AI-TOD small-object sharpness; blunt
IMG_SIZE = 800
A_MEAN, A_STD = 120.0, 30.0          # peak amplitude distribution (post-PSF peak intensity in gray-level units)
BG_MEAN = 40.0                       # background bias
SIGMA_CENTER = 0.5                   # prediction noise (per axis) in px
SIGMA_EDGE = 0.3                     # extra per-edge noise in px


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one_image(rng, n_sources, noise_sigma):
    im = np.full((IMG_SIZE, IMG_SIZE), BG_MEAN, np.float32)
    gboxes_cont = []           # continuous xyxy
    # place without severe overlap: reject sample if center within 4*wh of previous
    placed = []
    attempts = 0
    while len(placed) < n_sources and attempts < 30 * n_sources:
        attempts += 1
        w = rng.uniform(MIN_WH, MAX_WH)
        h = rng.uniform(MIN_WH, MAX_WH)
        margin = 8
        cx = rng.uniform(margin, IMG_SIZE - margin)
        cy = rng.uniform(margin, IMG_SIZE - margin)
        if any((abs(cx - px) < 1.5 * max(w, pw) and abs(cy - py) < 1.5 * max(h, ph)) for (px, py, pw, ph) in placed):
            continue
        placed.append((cx, cy, w, h))
    for (cx, cy, w, h) in placed:
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        A = float(np.clip(rng.normal(A_MEAN, A_STD), 20.0, 230.0))
        # render on a window around the source (fast); write back into im
        pad = int(np.ceil(4 * PSF_SIGMA + max(w, h))) + 2
        x0 = max(0, int(np.floor(x1)) - pad)
        y0 = max(0, int(np.floor(y1)) - pad)
        xe = min(IMG_SIZE, int(np.ceil(x2)) + pad)
        ye = min(IMG_SIZE, int(np.ceil(y2)) + pad)
        if xe - x0 <= 0 or ye - y0 <= 0:
            continue
        patch = P.render(np.array([x1, y1, x2, y2]), (ye - y0, xe - x0), (x0, y0), PSF_SIGMA, A=A, bg=(0.0, 0.0, 0.0))
        im[y0:ye, x0:xe] += patch.astype(np.float32)
        gboxes_cont.append((x1, y1, x2, y2))
    if noise_sigma > 0:
        im = im + rng.normal(0.0, noise_sigma, im.shape).astype(np.float32)
    im_u = np.clip(im, 0.0, 255.0).astype(np.uint8)
    return im_u, gboxes_cont


def rounded_box(xyxy_cont, rng=None, label_jitter=0.0):
    """Integer gt label. label_jitter > 0 (H14-B addendum, exploratory): each edge is rounded after adding
    N(0, label_jitter) px annotator error, so the label is no longer round(true edge). With label_jitter == 0 no
    random numbers are drawn, so B1/B2 data are reproduced bit for bit."""
    x1, y1, x2, y2 = xyxy_cont
    if label_jitter > 0:
        e = rng.normal(0.0, label_jitter, 4)
        x1, y1, x2, y2 = x1 + e[0], y1 + e[1], x2 + e[2], y2 + e[3]
    return (round(x1), round(y1), round(x2), round(y2))


def predicted_box(rng, xyxy_int):
    """Predicted (float) box = rounded-gt + center jitter + per-edge jitter; keep w,h positive."""
    cx = (xyxy_int[0] + xyxy_int[2]) / 2.0 + rng.normal(0.0, SIGMA_CENTER)
    cy = (xyxy_int[1] + xyxy_int[3]) / 2.0 + rng.normal(0.0, SIGMA_CENTER)
    w = max(1.0, (xyxy_int[2] - xyxy_int[0]) + rng.normal(0.0, SIGMA_EDGE))
    h = max(1.0, (xyxy_int[3] - xyxy_int[1]) + rng.normal(0.0, SIGMA_EDGE))
    x1 = cx - w / 2.0 + rng.normal(0.0, SIGMA_EDGE)
    y1 = cy - h / 2.0 + rng.normal(0.0, SIGMA_EDGE)
    x2 = x1 + w + rng.normal(0.0, SIGMA_EDGE)
    y2 = y1 + h + rng.normal(0.0, SIGMA_EDGE)
    return (x1, y1, x2, y2)


def estimate_snr(im, gboxes_int):
    """SNR per box with the same rule as h14b_step0."""
    im = im.astype(np.float32)
    out = []
    H, W = im.shape
    for (x1, y1, x2, y2) in gboxes_int:
        if x1 < 2 or y1 < 2 or x2 > W - 2 or y2 > H - 2 or x2 <= x1 or y2 <= y1:
            continue
        inside = im[int(y1):int(y2), int(x1):int(x2)]
        outer = im[max(0, int(y1) - 2):min(H, int(y2) + 2), max(0, int(x1) - 2):min(W, int(x2) + 2)].copy()
        iy1 = int(y1) - max(0, int(y1) - 2)
        ix1 = int(x1) - max(0, int(x1) - 2)
        outer[iy1:iy1 + int(y2 - y1), ix1:ix1 + int(x2 - x1)] = np.nan
        ring = outer[~np.isnan(outer)]
        if ring.size < 8 or inside.size == 0:
            continue
        bg_med = np.median(ring)
        bg_mad = np.median(np.abs(ring - bg_med)) * 1.4826
        if bg_mad < 1e-6:
            continue
        p95 = np.percentile(inside, 95)
        out.append(float((p95 - bg_med) / bg_mad))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="directory for images/, annotations.json, samples.npz, meta.json")
    ap.add_argument("--n-images", type=int, default=400)
    ap.add_argument("--sources-per-image", type=int, default=30)
    ap.add_argument("--noise-sigma", type=float, default=0.0, help="additive Gaussian noise (grayscale units). 0 = clean (B1)")
    ap.add_argument("--label-jitter", type=float, default=0.0,
                    help="H14-B addendum (exploratory): per-edge Gaussian annotator error (px) added before rounding; 0 = B1/B2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="metrics.json for run.py registry")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)

    img_dir = os.path.join(a.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    annos, images, samples_rows = [], [], []
    sample_id = 0
    ann_id = 1
    snrs = []
    for iid in range(a.n_images):
        im, gboxes_cont = one_image(rng, a.sources_per_image, a.noise_sigma)
        fname = f"synth_{iid:06d}.png"
        Image.fromarray(im, mode="L").save(os.path.join(img_dir, fname))
        images.append(dict(id=iid, file_name=fname, width=IMG_SIZE, height=IMG_SIZE))
        rounded = [rounded_box(b, rng, a.label_jitter) for b in gboxes_cont]
        snrs.extend(estimate_snr(im, rounded))
        for g in rounded:
            if g[2] <= g[0] or g[3] <= g[1]:
                continue
            w, h = g[2] - g[0], g[3] - g[1]
            annos.append(dict(id=ann_id, image_id=iid, category_id=0, iscrowd=0,
                              bbox=[float(g[0]), float(g[1]), float(w), float(h)],
                              area=float(w * h)))
            ann_id += 1
            p = predicted_box(rng, g)
            pw, ph = p[2] - p[0], p[3] - p[1]
            samples_rows.append((iid, 0, 0.9, [p[0], p[1], pw, ph], [float(g[0]), float(g[1]), float(w), float(h)]))
            sample_id += 1

    coco = dict(images=images, annotations=annos, categories=[dict(id=0, name="src", supercategory="src")])
    ann_path = os.path.join(a.out_dir, "annotations.json")
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(coco, f)

    image_id = np.array([r[0] for r in samples_rows], np.int64)
    category_id = np.array([r[1] for r in samples_rows], np.int64)
    score = np.array([r[2] for r in samples_rows], np.float32)
    pbox = np.array([r[3] for r in samples_rows], np.float64)
    gbox = np.array([r[4] for r in samples_rows], np.float64)
    order = np.argsort(image_id, kind="mergesort")
    npz_path = os.path.join(a.out_dir, "samples.npz")
    np.savez(npz_path,
             image_id=image_id[order], category_id=category_id[order],
             score=score[order], pbox=pbox[order], gbox=gbox[order])

    meta = dict(
        n_images=a.n_images,
        sources_per_image=a.sources_per_image,
        n_samples=int(len(samples_rows)),
        noise_sigma=a.noise_sigma,
        label_jitter=a.label_jitter,
        psf_sigma=PSF_SIGMA,
        sigma_center=SIGMA_CENTER,
        sigma_edge=SIGMA_EDGE,
        A_mean=A_MEAN, A_std=A_STD, bg_mean=BG_MEAN,
        snr=dict(n=len(snrs),
                 median=float(np.median(snrs)) if snrs else None,
                 p25=float(np.percentile(snrs, 25)) if snrs else None,
                 p75=float(np.percentile(snrs, 75)) if snrs else None),
        annotations_sha256=sha256(ann_path),
        samples_sha256=sha256(npz_path),
        img_dir=img_dir,
        samples=npz_path,
        annotations=ann_path,
    )
    meta_path = os.path.join(a.out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "snr"}))
    print("snr:", json.dumps(meta["snr"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
