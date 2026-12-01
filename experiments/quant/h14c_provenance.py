"""H14-B addendum section 12: provenance of the AI-TOD-v2 label/image mismatch (STATUS Q-V2-4).

Mechanism under test (exploratory finding, written into the addendum before any registered run):
the AI-TOD generation used wwtool's box round trip xyxy -> (cx, cy, w, h) -> xyxy. In wwtool commit efa3526
(2019-12-23, wwtool/transforms/bbox.py) that round trip is

    cx = (xmin + xmax) // 2 ;  xmin' = cx - w // 2 ;  xmax' = cx + w // 2

which keeps xmin and moves xmax inward by 1 px whenever w is odd (same for y). The kept / moved edges are therefore
known per source: xView and VisDrone went through it, DOTA / DIOR / Airbus-Ship did not (parity check, C1).

C1 (this file's CLI): reproduce the AI-TOD VisDrone boxes from the original VisDrone labels with that round trip and
report the exact-match rate against AI-TOD v1 and v2, plus width/height parity per source and AI-TOD size band.

  python -m experiments.quant.h14c_provenance --visdrone-root <raw/visdrone> --v1-trainval <json> --v1-test <json> \\
      --v2-trainval <json> --v2-test <json> --seed 0 --out {out}
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np

SOURCES = ("xview", "visdrone", "dota", "dior", "airbus")
LATTICE_SOURCES = ("xview", "visdrone")          # went through the efa3526 round trip
BANDS = (("verytiny", 0, 8), ("tiny", 8, 16), ("small", 16, 32), ("medium", 32, 1e9))


def source_of(file_name: str) -> str:
    """AI-TOD source dataset from the image file name (patterns checked on all 28,036 AI-TOD images)."""
    if re.match(r"^\d{7}_\d{5}_d_\d{7}__", file_name):
        return "visdrone"
    if re.match(r"^P\d{4}", file_name):
        return "dota"
    if re.match(r"^[0-9a-f]{9}", file_name):
        return "airbus"
    if re.match(r"^\d{1,4}__", file_name):
        return "xview"
    if re.match(r"^\d{5}\.", file_name):
        return "dior"
    return "other"


def efa3526_roundtrip(xywh):
    """wwtool@efa3526 xyxy2cxcywh followed by cxcywh2xyxy, on integer-valued (N, 4) xywh boxes. Returns xywh.
    The integer crop offset commutes with the round trip (cx shifts by an integer), so it can be applied before or after."""
    b = np.asarray(xywh, np.float64)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = x1 + b[:, 2], y1 + b[:, 3]
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    nx1, ny1, nx2, ny2 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
    return np.stack([nx1, ny1, nx2 - nx1, ny2 - ny1], 1)


def edge_keep_mask(image_ids, file_name_by_id, subset: str):
    """(N, 4) bool over edges (x1, y1, x2, y2) of each sample.
    clean   : edges the round trip cannot move = all edges of non-lattice sources + x1, y1 of lattice sources
    touched : x2, y2 of lattice sources (moved by -1 px whenever the source size was odd)
    nonlattice / lattice : all edges of non-lattice / lattice sources
    all     : every edge."""
    src = np.array([source_of(file_name_by_id[int(i)]) for i in image_ids])
    lat = np.isin(src, LATTICE_SOURCES)[:, None]
    far = np.array([False, False, True, True])[None, :]
    n = len(src)
    if subset == "all":
        return np.ones((n, 4), bool)
    if subset == "clean":
        return ~(lat & far)
    if subset == "touched":
        return lat & far
    if subset == "nonlattice":
        return np.repeat(~lat, 4, 1)
    if subset == "lattice":
        return np.repeat(lat, 4, 1)
    raise ValueError(subset)


def _band(side):
    for name, lo, hi in BANDS:
        if lo <= side < hi:
            return name
    return "medium"


def parity_table(ann):
    fn = {im["id"]: im["file_name"] for im in ann["images"]}
    rows = {}
    B = np.array([a["bbox"] for a in ann["annotations"]], np.float64)
    S = np.array([source_of(fn[a["image_id"]]) for a in ann["annotations"]])
    side = np.sqrt(B[:, 2] * B[:, 3])
    band = np.array([_band(s) for s in side])
    R = np.round(B)
    for s in SOURCES:
        rows[s] = {}
        for bn in ["all"] + [b[0] for b in BANDS]:
            m = (S == s) & ((band == bn) if bn != "all" else True)
            n = int(m.sum())
            rows[s][bn] = dict(n=n, even_w=float(np.mean(R[m, 2] % 2 == 0)) if n else None,
                               even_h=float(np.mean(R[m, 3] % 2 == 0)) if n else None,
                               even_x=float(np.mean(R[m, 0] % 2 == 0)) if n else None)
    return rows


def _visdrone_sources(root):
    out = {}
    for sp in ("train", "val", "test-dev", "test-challenge"):
        for f in glob.glob(os.path.join(root, f"VisDrone2019-DET-{sp}", "annotations", "*.txt")):
            out[os.path.basename(f)[:-4]] = f
    return out


def _read_visdrone(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        p = line.strip().rstrip(",").split(",")
        if len(p) >= 6 and p[0] != "":
            rows.append([float(v) for v in p[:6]])
    a = np.array(rows, np.float64).reshape(-1, 6)
    return a[(a[:, 5] != 0) & (a[:, 5] != 11)]   # wwtool visdrone_parse drops categories 0 (ignored) and 11 (others)


def visdrone_reproduction(ann, vis_src):
    """Exact-match rate of AI-TOD VisDrone boxes against (a) the source boxes shifted by the crop offset (identity) and
    (b) the same after the efa3526 round trip, by AI-TOD size band."""
    fn = {im["id"]: im["file_name"] for im in ann["images"]}
    by = {}
    for a in ann["annotations"]:
        by.setdefault(a["image_id"], []).append(a["bbox"])
    cnt = {k: Counter() for k in ["all"] + [b[0] for b in BANDS]}
    n_img = n_img_missing = 0
    for iid, f in fn.items():
        if source_of(f) != "visdrone":
            continue
        base, off = os.path.splitext(f)[0].split("__")
        if base not in vis_src:
            n_img_missing += 1
            continue
        n_img += 1
        ox, oy = map(int, off.split("_"))
        s = _read_visdrone(vis_src[base])[:, :4].copy()
        s[:, 0] -= ox
        s[:, 1] -= oy
        ident = Counter(map(tuple, np.round(s).astype(int).tolist()))
        rt = Counter(map(tuple, np.round(efa3526_roundtrip(s)).astype(int).tolist()))
        for b in by.get(iid, []):
            key = tuple(int(round(v)) for v in b)
            bn = _band(np.sqrt(b[2] * b[3]))
            for k in ("all", bn):
                cnt[k]["n"] += 1
                cnt[k]["identity"] += key in ident
                cnt[k]["roundtrip"] += key in rt
    res = {k: dict(n=int(c["n"]), exact_identity=c["identity"] / c["n"] if c["n"] else None,
                   exact_roundtrip=c["roundtrip"] / c["n"] if c["n"] else None) for k, c in cnt.items()}
    return dict(n_images=n_img, n_images_without_source=n_img_missing, by_band=res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--visdrone-root", required=True)
    ap.add_argument("--v1-trainval", required=True)
    ap.add_argument("--v1-test", required=True)
    ap.add_argument("--v2-trainval", required=True)
    ap.add_argument("--v2-test", required=True)
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic); accepted per experiment rules")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    vis = _visdrone_sources(a.visdrone_root)
    res = dict(n_visdrone_source_files=len(vis), mechanism="wwtool@efa3526 wwtool/transforms/bbox.py xyxy2cxcywh+cxcywh2xyxy")
    for ver, sp, p in (("v1", "trainval", a.v1_trainval), ("v1", "test", a.v1_test),
                       ("v2", "trainval", a.v2_trainval), ("v2", "test", a.v2_test)):
        ann = json.load(open(p, encoding="utf-8"))
        res[f"{ver}_{sp}"] = dict(path=p, parity=parity_table(ann), visdrone=visdrone_reproduction(ann, vis))
        r = res[f"{ver}_{sp}"]["visdrone"]["by_band"]["all"]
        print(ver, sp, json.dumps(r))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
