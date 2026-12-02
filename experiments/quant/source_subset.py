"""H14-B section 13.8: filter an AI-TOD-v2 GT JSON to images from a chosen set of source datasets.

Rule (fixed before any run in docs/phases/P2_H14B_resolution_signal.md section 13.8):
    keep image iff experiments.quant.h14c_provenance.source_of(file_name) is in --sources.
    All annotations on kept images are kept unchanged (no per-box filter).

Output: a filtered COCO-format GT JSON. Also a sidecar JSON with counts and a sha256 of the output.

  python -m experiments.quant.source_subset --gt <gt.json> --sources dota dior airbus --out-gt <path> --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.quant.h14c_provenance import SOURCES, source_of  # noqa: E402


def _hash(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(block), b""):
            h.update(ch)
    return h.hexdigest()


def filter_by_source(gt, sources):
    """Return (filtered_gt, stats). Images with source_of(file_name) in sources are kept with all their annotations."""
    keep_img_ids = {int(im["id"]) for im in gt["images"] if source_of(im["file_name"]) in sources}
    out = {k: v for k, v in gt.items() if k not in ("images", "annotations")}
    out["images"] = [im for im in gt["images"] if int(im["id"]) in keep_img_ids]
    out["annotations"] = [a for a in gt["annotations"] if int(a["image_id"]) in keep_img_ids]
    per_src_imgs = Counter(source_of(im["file_name"]) for im in gt["images"])
    per_src_imgs_kept = Counter(source_of(im["file_name"]) for im in out["images"])
    per_src_anns = Counter(source_of(next(im["file_name"] for im in gt["images"] if int(im["id"]) == int(a["image_id"]))) for a in gt["annotations"])
    # the above Counter is O(N*M); for 400k anns + 14k images that's slow — do it with a dict instead
    fn_by_id = {int(im["id"]): im["file_name"] for im in gt["images"]}
    per_src_anns = Counter(source_of(fn_by_id[int(a["image_id"])]) for a in gt["annotations"])
    stats = dict(
        sources=sorted(sources),
        n_images_total=len(gt["images"]), n_images_kept=len(out["images"]),
        n_annotations_total=len(gt["annotations"]), n_annotations_kept=len(out["annotations"]),
        images_per_source_total={s: int(per_src_imgs.get(s, 0)) for s in SOURCES},
        images_per_source_kept={s: int(per_src_imgs_kept.get(s, 0)) for s in SOURCES},
        annotations_per_source_total={s: int(per_src_anns.get(s, 0)) for s in SOURCES},
    )
    return out, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--sources", nargs="+", required=True, choices=SOURCES,
                    help="section 13.8: non-lattice is 'dota dior airbus' (sources never passed through the wwtool bug)")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic); accepted per experiment rules")
    ap.add_argument("--out-gt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gt = json.load(open(a.gt, encoding="utf-8"))
    out_gt, stats = filter_by_source(gt, set(a.sources))
    with open(a.out_gt, "w", encoding="utf-8") as f:
        json.dump(out_gt, f)
    res = dict(gt=a.gt, gt_sha256=_hash(a.gt), out_gt=a.out_gt, out_gt_sha256=_hash(a.out_gt), **stats)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("sources", "n_images_kept", "n_annotations_kept")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
