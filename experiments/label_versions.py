"""标注版本一致性（H11，PROTOCOL v2）：同一批图像的两个官方标注版本（AI-TOD v1 与 v2）互相“评测”能得到多少 AP。

把版本 A 的每个框当作分数 1.0 的“预测”，换到版本 B 的图像 id 与类别 id（图像按 file_name、类别按 name 对应），
写成 COCO 结果文件 `pred_<a>_as_pred.json`，再由 `python -m eval.evaluate --dataset aitodv2 --pred ...` 评测（B 为 gt）。
得到的 AP_verytiny 等 = 两个标注版本之间的一致性；任何检测器在这个 gt 上的同档 AP 都应对照它来读。

另外直接统计（不经 AP）：按 B 的尺寸档，A、B 框一对一贪心匹配（IoU ≥ 0.1，与 eval/extras._greedy 相同）后的
  matched_frac        B 中有 A 框对应的比例
  identical_frac      匹配对中四个坐标都相同（|差| < 1e-6）的比例
  iou_median          匹配对 IoU 的中位数
  hit75 / hit50       B 中 IoU ≥ 0.75 / 0.5 的比例（分母为该档全部 B 框）
  center_err_median_px、abs_logscale_err_median

注意：v2 是在 v1 基础上重新标注的（AI-TOD-v2 项目页：减少漏标与位置错误），两者**不是独立标注**；
一致性高可能只是 v2 保留了 v1 的框，所以这是对标注噪声的**下界**式参考，不是独立标注者之间的一致性。
所有分数相同（1.0），AP 的排序由同分时的顺序决定（np_cocoeval 与官方一样用稳定排序）。

  python scripts/run.py --phase P1 --hypothesis H11 --seed 0 --note "test: v1 vs v2" -- python experiments/label_versions.py \\
      --a <aitod_test_v1_1.0.json> --b <aitodv2 test.json> --name-a v1 --out {out}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.extras import _greedy  # noqa: E402
from eval.np_cocoeval import params_aitod  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_b_space(A, B):
    """A 的标注 → B 的 image_id / category_id 下的预测列表；返回 (预测, 未对应的图像数, 未对应的类别名)。"""
    img_b = {i["file_name"]: i["id"] for i in B["images"]}
    img_a = {i["id"]: i["file_name"] for i in A["images"]}
    cat_b = {c["name"]: c["id"] for c in B["categories"]}
    cat_a = {c["id"]: c["name"] for c in A["categories"]}
    missing_img = sum(1 for fn in img_a.values() if fn not in img_b)
    missing_cat = sorted({n for n in cat_a.values() if n not in cat_b})
    out = []
    for a in A["annotations"]:
        if a.get("iscrowd", 0):
            continue
        fn, cn = img_a.get(a["image_id"]), cat_a.get(a["category_id"])
        if fn not in img_b or cn not in cat_b:
            continue
        out.append(dict(image_id=img_b[fn], category_id=cat_b[cn], bbox=[float(v) for v in a["bbox"]], score=1.0))
    return out, missing_img, missing_cat


def agreement(preds, B, params):
    def band(area):
        for (lo, hi), lbl in zip(params.areaRng[1:], params.areaRngLbl[1:]):
            if lo <= area < hi:
                return lbl
        return params.areaRngLbl[-1]
    gts = defaultdict(list)
    for g in B["annotations"]:
        if not g.get("iscrowd", 0):
            gts[(g["image_id"], g["category_id"])].append(g)
    pr = defaultdict(list)
    for p in preds:
        pr[(p["image_id"], p["category_id"])].append(p)
    n_b = defaultdict(int)
    for k, gl in gts.items():
        for g in gl:
            n_b[band(g["area"])] += 1
    rec = defaultdict(list)
    for k, gl in gts.items():
        g2, pairs = _greedy(gl, pr.get(k, []), 0.1)
        for di, gj, iou in pairs:
            d, g = pr[k][di]["bbox"], g2[gj]["bbox"]
            same = all(abs(x - y) < 1e-6 for x, y in zip(d, g))
            c = np.hypot((d[0] + d[2] / 2) - (g[0] + g[2] / 2), (d[1] + d[3] / 2) - (g[1] + g[3] / 2))
            ls = [abs(np.log(max(d[2], 1e-6) / g[2])), abs(np.log(max(d[3], 1e-6) / g[3]))]
            rec[band(g2[gj]["area"])].append((iou, same, c, ls))
    out = {}
    for b, n in n_b.items():
        r = rec.get(b, [])
        ious = np.array([x[0] for x in r]) if r else np.zeros(0)
        out[b] = dict(n_b=n, n_matched=len(r), matched_frac=len(r) / n if n else None,
                      identical_frac=float(np.mean([x[1] for x in r])) if r else None,
                      iou_median=float(np.median(ious)) if r else None,
                      hit50=float((ious >= 0.5).sum() / n) if n else None,
                      hit75=float((ious >= 0.75).sum() / n) if n else None,
                      center_err_median_px=float(np.median([x[2] for x in r])) if r else None,
                      abs_logscale_err_median=float(np.median([v for x in r for v in x[3]])) if r else None)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="当作预测的标注版本（如 v1）")
    p.add_argument("--b", required=True, help="当作 gt 的标注版本（如 v2，须与 eval 的 gt 为同一文件内容）")
    p.add_argument("--name-a", default="v1")
    p.add_argument("--seed", type=int, default=0, help="无随机性；为符合实验规则而保留")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    A = json.load(open(a.a, encoding="utf-8"))
    B = json.load(open(a.b, encoding="utf-8"))
    preds, mi, mc = to_b_space(A, B)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    fn = f"pred_{a.name_a}_as_pred.json"
    json.dump(preds, open(os.path.join(out_dir, fn), "w", encoding="utf-8"))
    res = dict(args=vars(a), a_sha256=sha256(a.a), b_sha256=sha256(a.b),
               n_a_annotations=len(A["annotations"]), n_b_annotations=len(B["annotations"]),
               n_pred=len(preds), unmatched_images_a=mi, unmatched_categories_a=mc, pred_file=fn,
               agreement=agreement(preds, B, params_aitod()))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res["agreement"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
