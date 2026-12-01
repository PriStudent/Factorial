"""H14-B section 13.3: build the 2-seed consensus GT subset for the H14-A robustness re-test.

Rule (fixed before any run, docs/phases/P2_H14B_resolution_signal.md section 13.3):
    keep GT box g iff BOTH seed-A and seed-B predictions contain >= 1 p with IoU(p, g) >= 0.5 and p.score >= 0.3.

Inputs (COCO-format predictions and GT; predictions can be multi-GB streamed from disk):
    --pred-a / --pred-b : COCO result JSONs (list of {image_id, category_id, bbox[xywh], score}).
    --gt : COCO GT JSON. Output --out-gt is the same shape but annotations filtered to the consensus subset; images with no surviving annotation are removed.

Options the prereg freezes:
    --iou-thr 0.5
    --score-thr 0.3
Both are command-line arguments so the scripts/run.py record carries them, but the default equals the prereg value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np


def _hash(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(block), b""):
            h.update(ch)
    return h.hexdigest()


def stream_predictions(path, score_thr):
    """Yield (image_id, [x1, y1, x2, y2], score) for score >= score_thr, parsing the JSON array object-by-object.

    Assumes the file is '[\\n  {..}, {..}, ..]\\n' or similar. We scan byte-by-byte tracking brace depth inside string/escape
    states to find the exact slice for each object; json.loads handles the parsing within. Streaming keeps peak memory
    at O(1 object) rather than O(file size) -- the AI-TOD-v2 test predictions file is multi-GB.
    """
    buf = bytearray()
    depth = 0
    in_str = False
    esc = False
    started = False
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            for b in chunk:
                if not started:
                    if b == 0x7B:                       # '{'
                        started = True
                        depth = 1
                        buf = bytearray([b])
                    continue
                buf.append(b)
                if esc:
                    esc = False
                    continue
                if in_str:
                    if b == 0x5C:                       # backslash
                        esc = True
                    elif b == 0x22:                     # '"'
                        in_str = False
                    continue
                if b == 0x22:
                    in_str = True
                elif b == 0x7B:
                    depth += 1
                elif b == 0x7D:                         # '}'
                    depth -= 1
                    if depth == 0:
                        obj = json.loads(bytes(buf))
                        if obj.get("score", 1.0) >= score_thr:
                            x, y, w, h = obj["bbox"]
                            yield int(obj["image_id"]), [float(x), float(y), float(x + w), float(y + h)], float(obj.get("score", 1.0))
                        started = False
                        buf = bytearray()


def group_predictions_by_image(path, score_thr):
    """{image_id: np.ndarray shape (K, 4) xyxy}; keeps only predictions with score >= score_thr."""
    by = defaultdict(list)
    for iid, xyxy, _s in stream_predictions(path, score_thr):
        by[iid].append(xyxy)
    return {iid: np.asarray(v, np.float64) for iid, v in by.items()}


def has_match(gt_xyxy, pred_xyxy, iou_thr):
    """True iff any pred has IoU >= iou_thr with the single GT box (both xyxy)."""
    if pred_xyxy.shape[0] == 0:
        return False
    px1, py1, px2, py2 = pred_xyxy[:, 0], pred_xyxy[:, 1], pred_xyxy[:, 2], pred_xyxy[:, 3]
    gx1, gy1, gx2, gy2 = gt_xyxy
    ix1 = np.maximum(px1, gx1)
    iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2)
    iy2 = np.minimum(py2, gy2)
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    pa = np.clip(px2 - px1, 0, None) * np.clip(py2 - py1, 0, None)
    ga = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    iou = inter / np.maximum(pa + ga - inter, 1e-12)
    return bool(np.max(iou) >= iou_thr)


def consensus_filter(gt, preds_a, preds_b, iou_thr):
    """Return filtered copy of the GT dict: only annotations whose GT box has a hit in both preds dicts;
    images with no surviving annotation are removed. Returns (filtered_gt, stats)."""
    keep_ann_idx = []
    kept_img_ids = set()
    n_in_a = n_in_b = n_in_both = 0
    for i, a in enumerate(gt["annotations"]):
        iid = int(a["image_id"])
        x, y, w, h = a["bbox"]
        g = (float(x), float(y), float(x + w), float(y + h))
        pa = preds_a.get(iid)
        pb = preds_b.get(iid)
        ha = pa is not None and has_match(g, pa, iou_thr)
        hb = pb is not None and has_match(g, pb, iou_thr)
        n_in_a += int(ha)
        n_in_b += int(hb)
        if ha and hb:
            n_in_both += 1
            keep_ann_idx.append(i)
            kept_img_ids.add(iid)
    out = {k: v for k, v in gt.items() if k not in ("images", "annotations")}
    out["annotations"] = [gt["annotations"][i] for i in keep_ann_idx]
    out["images"] = [im for im in gt["images"] if int(im["id"]) in kept_img_ids]
    stats = dict(n_gt_total=len(gt["annotations"]), n_gt_in_a=n_in_a, n_gt_in_b=n_in_b, n_gt_in_both=n_in_both,
                 n_images_total=len(gt["images"]), n_images_kept=len(kept_img_ids), iou_thr=float(iou_thr))
    return out, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-a", required=True)
    ap.add_argument("--pred-b", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic); accepted per experiment rules")
    ap.add_argument("--out-gt", required=True, help="filtered GT JSON; defaults next to --out")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.stderr.write(f"loading preds-a (score>={a.score_thr})...\n")
    pa = group_predictions_by_image(a.pred_a, a.score_thr)
    sys.stderr.write(f"  images with preds-a = {len(pa)}, boxes = {sum(len(v) for v in pa.values())}\n")
    sys.stderr.write(f"loading preds-b (score>={a.score_thr})...\n")
    pb = group_predictions_by_image(a.pred_b, a.score_thr)
    sys.stderr.write(f"  images with preds-b = {len(pb)}, boxes = {sum(len(v) for v in pb.values())}\n")
    gt = json.load(open(a.gt, encoding="utf-8"))
    out_gt, stats = consensus_filter(gt, pa, pb, a.iou_thr)
    with open(a.out_gt, "w", encoding="utf-8") as f:
        json.dump(out_gt, f)
    res = dict(pred_a=a.pred_a, pred_a_sha256=_hash(a.pred_a), pred_b=a.pred_b, pred_b_sha256=_hash(a.pred_b),
               gt=a.gt, gt_sha256=_hash(a.gt), iou_thr=float(a.iou_thr), score_thr=float(a.score_thr),
               out_gt=a.out_gt, out_gt_sha256=_hash(a.out_gt), **stats)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("n_gt_total", "n_gt_in_a", "n_gt_in_b", "n_gt_in_both",
                                          "n_images_total", "n_images_kept")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
