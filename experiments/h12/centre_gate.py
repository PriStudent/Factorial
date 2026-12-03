"""P3-3 门（H15）：中心误差的配对比较。规则见 docs/phases/P3_inference_loop_ir.md “P3-3 设计增补”。

  python -m experiments.h12.centre_gate --gt <holdout.json> --orig <pred> --head <refined> --box <refined> --ctrl <pred> \
      [--h12head <refined>] --seed 0 --out {out}

head/box/h12head 与 orig 下标一一对应（精修只改框），用 orig 上的匹配；ctrl 单独匹配，与 orig 只比较共同匹配到的 gt。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from eval.evaluate import sha256  # noqa: E402
from eval.np_cocoeval import params_aitod  # noqa: E402
from experiments.diag_size_center import match  # noqa: E402

BANDS = {"lt16": (0.0, 16.0), "verytiny": (0.0, 8.0), "tiny": (8.0, 16.0)}


def errors(box, g):
    """(中心欧氏距离 px, |log w 比|, |log h 比|)。box、g 为 xywh。"""
    d = np.hypot(box[0] + box[2] / 2 - g[0] - g[2] / 2, box[1] + box[3] / 2 - g[1] - g[3] / 2)
    return (float(d), abs(float(np.log(max(box[2], 1e-3) / max(g[2], 1e-3)))),
            abs(float(np.log(max(box[3], 1e-3) / max(g[3], 1e-3)))))


def cluster_ci(image_ids, diff, image_pool, n_boot, seed):
    """合并均值差（和/数）及按图像整群重采样的 95% 区间；image_pool 含没有框的图像。"""
    pos = {int(v): k for k, v in enumerate(image_pool)}
    s, n = np.zeros(len(image_pool)), np.zeros(len(image_pool))
    for i, d in zip(image_ids, diff):
        s[pos[int(i)]] += d
        n[pos[int(i)]] += 1
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        k = rng.integers(0, len(image_pool), len(image_pool))
        if n[k].sum() > 0:
            boot.append(s[k].sum() / n[k].sum())
    return dict(mean_diff=float(s.sum() / n.sum()), ci95=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
                n_boxes=int(n.sum()), n_images_with_boxes=int((n > 0).sum()))


def side(g):
    return float(np.sqrt(g["bbox"][2] * g["bbox"][3]))


def compare(rows_a, rows_b, pool, n_boot, seed):
    """rows: {gt id: (image_id, side, errors)}；只比较两边都有的 gt；差 = a − b。"""
    out = {}
    common = sorted(set(rows_a) & set(rows_b))
    for name, (lo, hi) in BANDS.items():
        k = [i for i in common if lo <= rows_a[i][1] < hi]
        if not k:
            continue
        img = [rows_a[i][0] for i in k]
        ea, eb = np.array([rows_a[i][2] for i in k]), np.array([rows_b[i][2] for i in k])
        r = cluster_ci(img, ea[:, 0] - eb[:, 0], pool, n_boot, seed)
        r.update(mean_a=float(ea[:, 0].mean()), mean_b=float(eb[:, 0].mean()),
                 mean_abs_logw=[float(ea[:, 1].mean()), float(eb[:, 1].mean())],
                 mean_abs_logh=[float(ea[:, 2].mean()), float(eb[:, 2].mean())],
                 n_only_a=sum(1 for i in rows_a if i not in rows_b and lo <= rows_a[i][1] < hi),
                 n_only_b=sum(1 for i in rows_b if i not in rows_a and lo <= rows_b[i][1] < hi))
        out[name] = r
    return out


def rows(matched, dets):
    return {g["id"]: (g["image_id"], side(g), errors(dets[i]["bbox"], g["bbox"])) for i, g in matched.items() if side(g) < 16}


def run(gt, orig, head, box, ctrl, h12head=None, n_boot=2000, seed=0):
    max_det = params_aitod().maxDets[-1]
    m = match(gt, orig, max_det)
    for name, d in (("head", head), ("box", box)) + ((("h12head", h12head),) if h12head is not None else ()):
        if len(d) != len(orig) or any(x["image_id"] != y["image_id"] or x["category_id"] != y["category_id"] or x["score"] != y["score"]
                                      for x, y in zip(d, orig)):
            raise ValueError(f"{name} 与 orig 的预测不是一一对应")
    pool = sorted(im["id"] for im in gt["images"])
    R = dict(orig=rows(m, orig), head=rows(m, head), box=rows(m, box), ctrl=rows(match(gt, ctrl, max_det), ctrl))
    if h12head is not None:
        R["h12head"] = rows(m, h12head)
    pairs = [("head_orig", "head", "orig"), ("head_box", "head", "box"), ("head_ctrl", "head", "ctrl"), ("box_orig", "box", "orig")]
    if h12head is not None:
        pairs += [("head_h12head", "head", "h12head"), ("h12head_orig", "h12head", "orig")]
    comp = {k: compare(R[a], R[b], pool, n_boot, seed) for k, a, b in pairs}
    passed = {k: bool(comp[k]["lt16"]["ci95"][1] < 0) for k in ("head_orig", "head_box", "head_ctrl")}
    return dict(n_gt_matched={k: len(v) for k, v in R.items()}, comparisons=comp, judged=passed, gate_passed=all(passed.values()))


def main(argv=None):
    p = argparse.ArgumentParser()
    for name in ("gt", "orig", "head", "box", "ctrl"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--h12head")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    load = lambda f: json.load(open(f, encoding="utf-8"))
    paths = {k: getattr(a, k) for k in ("gt", "orig", "head", "box", "ctrl", "h12head") if getattr(a, k)}
    res = run(load(a.gt), load(a.orig), load(a.head), load(a.box), load(a.ctrl),
              load(a.h12head) if a.h12head else None, a.n_boot, a.seed)
    res.update(paths=paths, sha256={k: sha256(v) for k, v in paths.items()}, n_boot=a.n_boot, seed=a.seed)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: res["comparisons"][k]["lt16"] for k in ("head_orig", "head_box", "head_ctrl")}))
    print("GATE", "PASS" if res["gate_passed"] else "FAIL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
