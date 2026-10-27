"""预实验 3（P1 任务 4，H2）：对检测器的**真实预测框**做物理 MAP 细化，输出同格式的预测文件，交给 eval/ 评测。

与 pre2 的区别：pre2 用人工扰动的 GT 框（上界）；这里用检测器实际输出，包括误检与漏检，回答“真实使用时是否有用”。

  # 真实数据（holdout 上调参；参数提交后再在 test 上跑一次）
  python scripts/run.py --phase P1 --hypothesis H2 --seed 0 --note "holdout" -- \\
      python experiments/pre3_refine_predictions.py --pred outputs/<ID>/predictions_holdout.json \\
      --gt $GEOPHYS_DATA/coco/aitodv2/annotations/holdout.json --images $GEOPHYS_DATA/coco/aitodv2/images/trainval \\
      --sigma <σ_p> --prior-std <实测> --kappa-power 0.5 --dilation <Δx> <Δy> --score-min 0.05 \\
      --out-pred {run_dir}/predictions_refined.json --out {out}
  # 随后：python -m eval.compare --dataset holdout_aitodv2 --pred-a <refined> --pred-b <原始> ...
  # 合成数据自检（本环境可跑）：--synthetic

规则：
  - 只修改框坐标，不改分数、类别、数量（因此 AP 的变化只来自定位）
  - 分数 < --score-min 的框原样保留（不拟合，节省时间；阈值须在 holdout 上选定）
  - 邻近目标掩膜用同一图中分数 ≥ --score-min 的其他预测框（psf.refine_boxes 的 mask_neighbors）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geophys.core_np import psf  # noqa: E402


def xywh_to_xyxy(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.c_[b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]


def xyxy_to_xywh(b):
    return np.c_[b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]


def refine_image(img, dets, args):
    """dets: 该图的预测列表。返回新列表（顺序与输入相同）与统计。"""
    idx = [i for i, d in enumerate(dets) if d["score"] >= args.score_min]
    out = [dict(d) for d in dets]
    if not idx:
        return out, dict(fitted=0, accepted=0, shift=[])
    boxes = xywh_to_xyxy([dets[i]["bbox"] for i in idx])
    kw = dict(prior_std=None if args.no_prior else args.prior_std, kappa_power=args.kappa_power)
    new, results = psf.refine_boxes(img, boxes, args.sigma, mask_neighbors=True, **kw)
    if any(args.dilation):
        acc = np.array([r is not None and r.accepted for r in results])
        new[acc] = psf.apply_dilation(new[acc], tuple(args.dilation))   # 物理边界 → 标注口径，只作用于被修正的框
    shift = []
    for j, i in enumerate(idx):
        r = results[j]
        if r is not None and r.accepted:
            nb = xyxy_to_xywh(new[j:j + 1])[0]
            if nb[2] > 0 and nb[3] > 0:
                out[i]["bbox"] = [float(v) for v in nb]
                shift.append(float(np.abs(new[j] - boxes[j]).max()))
    return out, dict(fitted=len(idx), accepted=len(shift), shift=shift)


def load_gray(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"), dtype=float)


def run_real(args):
    gt = json.load(open(args.gt, encoding="utf-8"))
    preds = json.load(open(args.pred, encoding="utf-8"))
    by = {}
    for d in preds:
        by.setdefault(d["image_id"], []).append(d)
    imgs = sorted(gt["images"], key=lambda im: im["id"])
    if args.max_images:
        imgs = imgs[:args.max_images]
    keep = {im["id"] for im in imgs}
    out, st = [], dict(fitted=0, accepted=0, shift=[])
    for im in imgs:
        dets = by.get(im["id"], [])
        if not dets:
            continue
        new, s = refine_image(load_gray(os.path.join(args.images, im["file_name"])), dets, args)
        out += new
        for k in ("fitted", "accepted"):
            st[k] += s[k]
        st["shift"] += s["shift"]
    out += [d for d in preds if d["image_id"] not in keep] if not args.max_images else []
    return out, st, len(imgs)


def run_synthetic(args):
    """合成场景 + 模拟检测器（GT 抖动 + 随机误检），用于自检。返回 (gt, 原始预测, 细化预测, 统计)。"""
    from geophys.synth import make_scene
    rng = np.random.default_rng(args.seed)
    images, anns, raw, refined = [], [], [], []
    st = dict(fitted=0, accepted=0, shift=[])
    for k in range(args.n_synth):
        img, boxes, _ = make_scene(seed=100000 * args.seed + k, clutter=args.clutter)
        iid = k + 1
        images.append({"id": iid, "file_name": f"{k}.png", "width": img.shape[1], "height": img.shape[0]})
        dets = []
        for b in boxes:
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1,
                         "bbox": [float(b[0]), float(b[1]), float(w), float(h)], "area": float(w * h), "iscrowd": 0})
            j = b + rng.normal(0, args.jitter, 4)
            dets.append({"image_id": iid, "category_id": 1, "bbox": [float(v) for v in xyxy_to_xywh(j[None])[0]],
                         "score": float(rng.uniform(0.3, 1.0))})
        for _ in range(3):
            x, y = rng.uniform(0, img.shape[1] - 12, 2)
            s = rng.uniform(4, 10)
            dets.append({"image_id": iid, "category_id": 1, "bbox": [float(x), float(y), float(s), float(s)],
                         "score": float(rng.uniform(0.0, 0.5))})
        new, s = refine_image(img, dets, args)
        raw += dets
        refined += new
        for key in ("fitted", "accepted"):
            st[key] += s[key]
        st["shift"] += s["shift"]
    gt = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "obj"}]}
    return gt, raw, refined, st


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--pred")
    p.add_argument("--gt")
    p.add_argument("--images")
    p.add_argument("--sigma", type=float, default=0.8)
    p.add_argument("--prior-std", type=float, default=1.0)
    p.add_argument("--no-prior", action="store_true")
    p.add_argument("--kappa-power", type=float, default=0.5)
    p.add_argument("--dilation", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument("--score-min", type=float, default=0.05)
    p.add_argument("--max-images", type=int)
    p.add_argument("--n-synth", type=int, default=20)
    p.add_argument("--jitter", type=float, default=1.0)
    p.add_argument("--clutter", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-pred")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    t0 = time.time()
    res = dict(args=vars(a))
    if a.synthetic:
        from eval.np_cocoeval import COCOEvalNP, params_aitod
        gt, raw, ref, st = run_synthetic(a)
        res["scope"] = "synthetic"
        res["before"] = COCOEvalNP(gt, raw, params_aitod()).evaluate().summarize()
        res["after"] = COCOEvalNP(gt, ref, params_aitod()).evaluate().summarize()
        out_pred = ref
    else:
        if not (a.pred and a.gt and a.images and a.out_pred):
            sys.exit("真实数据模式需要 --pred --gt --images --out-pred")
        out_pred, st, n = run_real(a)
        res["scope"] = "real"
        res["n_images"] = n
    sh = np.array(st["shift"]) if st["shift"] else np.zeros(0)
    res["stats"] = dict(fitted=st["fitted"], accepted=st["accepted"],
                        accept_rate=st["accepted"] / st["fitted"] if st["fitted"] else float("nan"),
                        max_side_shift_median_px=float(np.median(sh)) if sh.size else None,
                        seconds=round(time.time() - t0, 2))
    if a.out_pred:
        json.dump(out_pred, open(a.out_pred, "w"))
    json.dump(res, open(a.out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
