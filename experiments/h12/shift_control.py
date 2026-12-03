"""实验 1：像素头正控（docs/phases/P3_inference_loop_ir.md）。

  build: gt（< 16 px）加已知噪声 → samples.npz（训练）或预测 json（评估）
  score: 精修前、head、box 的中心误差与按图像整群 bootstrap
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from eval.evaluate import sha256  # noqa: E402
from experiments.h12 import data as D  # noqa: E402
from experiments.h12.centre_gate import cluster_ci, errors  # noqa: E402

SIGMA_CENTRE = 1.5
SIGMA_LOGWH = 0.15
SCORE = 0.5


def jitter(gt, seed):
    """返回 (anns, 噪声框 N×4)：只取 sqrt(w·h) < 16 的非 crowd gt。"""
    anns = [a for a in gt["annotations"] if not a.get("iscrowd") and a["bbox"][2] > 0 and a["bbox"][3] > 0
            and np.sqrt(a["bbox"][2] * a["bbox"][3]) < 16]
    anns.sort(key=lambda a: (a["image_id"], a["id"]))
    g = np.array([a["bbox"] for a in anns], np.float64).reshape(-1, 4)
    rng = np.random.default_rng(seed)
    centre = g[:, :2] + g[:, 2:] / 2 + rng.normal(0, SIGMA_CENTRE, (len(g), 2))
    wh = g[:, 2:] * np.exp(rng.normal(0, SIGMA_LOGWH, (len(g), 2)))
    return anns, np.concatenate([centre - wh / 2, wh], axis=1)


def as_samples(anns, boxes):
    return dict(image_id=np.array([a["image_id"] for a in anns], np.int64), category_id=np.array([a["category_id"] for a in anns], np.int64),
                score=np.full(len(anns), SCORE, np.float32), pbox=boxes, gbox=np.array([a["bbox"] for a in anns], np.float64).reshape(-1, 4))


def as_dets(anns, boxes):
    return [dict(image_id=a["image_id"], category_id=a["category_id"], score=SCORE, bbox=[float(v) for v in b], gt_id=a["id"])
            for a, b in zip(anns, boxes)]


def score(gt, orig, head, box, n_boot=2000, seed=0):
    g = {a["id"]: a["bbox"] for a in gt["annotations"]}
    for d in (head, box):
        if [x["gt_id"] for x in d] != [x["gt_id"] for x in orig]:
            raise ValueError("预测与噪声框不是一一对应")
    pool = sorted(im["id"] for im in gt["images"])
    img = [x["image_id"] for x in orig]
    e = {k: np.array([errors(x["bbox"], g[x["gt_id"]])[0] for x in d]) for k, d in (("before", orig), ("head", head), ("box", box))}
    res = dict(n_boxes=len(orig), mean_error={k: float(v.mean()) for k, v in e.items()},
               head_over_before=float(e["head"].mean() / e["before"].mean()),
               head_minus_before=cluster_ci(img, e["head"] - e["before"], pool, n_boot, seed),
               head_minus_box=cluster_ci(img, e["head"] - e["box"], pool, n_boot, seed))
    res["can_learn"] = bool(res["head_over_before"] <= 0.7 and res["head_minus_box"]["ci95"][1] < 0)
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    s = sub.add_parser("score")
    for q in (b, s):
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--out", required=True)
    b.add_argument("--dataset", default="aitodv2")
    for n in ("gt", "orig", "head", "box"):
        s.add_argument("--" + n, required=True)
    a = p.parse_args(argv)
    load = lambda f: json.load(open(f, encoding="utf-8"))
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if a.cmd == "build":
        res = dict(sigma_centre_px=SIGMA_CENTRE, sigma_logwh=SIGMA_LOGWH, seed=a.seed)
        for split, seed in (("train_sub", a.seed), ("holdout", a.seed + 1)):
            ann = D.split_paths(a.dataset, split)[1]
            anns, boxes = jitter(load(ann), seed)
            if split == "train_sub":
                path = os.path.join(out_dir, "samples.npz")
                D.save_samples(path, as_samples(anns, boxes))
            else:
                path = os.path.join(out_dir, "holdout_jitter.json")
                json.dump(as_dets(anns, boxes), open(path, "w", encoding="utf-8"))
            res[split] = dict(gt=ann, gt_sha256=sha256(ann), n=len(anns), out=os.path.basename(path), out_sha256=sha256(path))
    else:
        res = score(load(a.gt), load(a.orig), load(a.head), load(a.box), seed=a.seed)
        res.update(paths={n: getattr(a, n) for n in ("gt", "orig", "head", "box")})
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res if a.cmd == "score" else {k: res[k]["n"] for k in ("train_sub", "holdout")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
