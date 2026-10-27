"""预实验 2：物理头的上界实验（不需要训练，CPU 可跑）。

问题：在“框已经大致正确”的理想条件下，只靠 PSF 拟合修正，能不能把 IoU≥0.75 的命中率提上去？
如果连这种理想条件都没有收益，物理头路线应放弃（关口 2 的前置判据）。

做法：对每个 GT 框加高斯扰动（标准差 --jitter 像素）→ 物理拟合修正 →
      比较修正前后的 IoU、中心误差，以及 IoU≥0.5/0.75 的命中率，并按 AI-TOD 尺寸档分组。

两种数据来源：
  --synthetic            用 geophys.synth 生成（本环境可跑，结论仅限合成数据）
  --coco ANN --images DIR  真实 COCO 格式数据（需在服务器上运行）

真实数据上必须先用训练集估计标注口径膨胀量 Δ（--calib-split），再在验证集上评估，避免信息泄漏。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geophys.core_np import metrics, psf  # noqa: E402
from geophys.synth import make_scene  # noqa: E402


def size_bin(w, h):
    a = w * h
    for name, (lo, hi) in metrics.AITOD_AREA_RANGES.items():
        if lo <= a < hi:
            return name
    return "medium"


def run_on_image(img, gt, sigma, jitter, rng, dilation=(0.0, 0.0), **fit_kw):
    rows = []
    noisy = gt + rng.normal(0, jitter, gt.shape)
    refined, results = psf.refine_boxes(img, noisy, sigma, **fit_kw)
    refined = psf.apply_dilation(refined, dilation) if any(dilation) else refined
    for g, b0, b1, res in zip(gt, noisy, refined, results):
        iou0 = metrics.pairwise_iou(b0[None], g[None])[0, 0]
        iou1 = metrics.pairwise_iou(b1[None], g[None])[0, 0]
        e0 = metrics.localization_errors(b0[None], g[None])["center_err_px"][0]
        e1 = metrics.localization_errors(b1[None], g[None])["center_err_px"][0]
        rows.append(dict(bin=size_bin(g[2] - g[0], g[3] - g[1]), iou_before=iou0, iou_after=iou1,
                         cerr_before=e0, cerr_after=e1,
                         accepted=bool(res is not None and res.accepted)))
    return rows


def summarize(rows):
    out = {}
    for name in ["all"] + list(metrics.AITOD_AREA_RANGES):
        r = [x for x in rows if name == "all" or x["bin"] == name]
        if not r:
            continue
        f = lambda k: np.array([x[k] for x in r])
        out[name] = dict(
            n=len(r),
            accept_rate=float(f("accepted").mean()),
            hit50_before=float((f("iou_before") >= 0.5).mean()),
            hit50_after=float((f("iou_after") >= 0.5).mean()),
            hit75_before=float((f("iou_before") >= 0.75).mean()),
            hit75_after=float((f("iou_after") >= 0.75).mean()),
            cerr_med_before=float(np.median(f("cerr_before"))),
            cerr_med_after=float(np.median(f("cerr_after"))),
        )
    return out


def load_coco(ann_path, img_dir, max_images=None):
    from PIL import Image
    with open(ann_path) as f:
        coco = json.load(f)
    by_img = {}
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            continue
        x, y, w, h = a["bbox"]
        by_img.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    for k, im in enumerate(coco["images"]):
        if max_images and k >= max_images:
            break
        if im["id"] not in by_img:
            continue
        arr = np.asarray(Image.open(os.path.join(img_dir, im["file_name"])).convert("L"), float)
        yield arr, np.array(by_img[im["id"]], float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--coco")
    p.add_argument("--images")
    p.add_argument("--max-images", type=int, default=200)
    p.add_argument("--sigma", type=float, default=0.8, help="PSF σ（像素）；真实数据需先标定")
    p.add_argument("--jitter", type=float, default=1.0)
    p.add_argument("--dilation", type=float, nargs=2, default=(0.0, 0.0))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--true-sigma", type=float, default=None,
                   help="仅合成模式：生成图像用的真实 PSF σ，与 --sigma 不同即模拟模型失配")
    p.add_argument("--clutter", type=float, default=0.0, help="仅合成模式：背景杂波幅度")
    p.add_argument("--prior-std", type=float, default=None,
                   help="检测框先验标准差（像素）；默认等于 --jitter。真实数据应取检测器在验证集上的实测误差")
    p.add_argument("--no-prior", action="store_true", help="关闭先验（纯最大似然，对照用）")
    p.add_argument("--kappa-power", type=float, default=0.5, help="空间相关修正强度，0~1")
    p.add_argument("--out", default="pre2_result.json")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    fit_kw = dict(prior_std=None if a.no_prior else (a.prior_std or a.jitter), kappa_power=a.kappa_power)
    rows = []
    if a.synthetic:
        for s in range(a.max_images):
            img, gt, _ = make_scene(h=128, w=128, n_obj=10, size_range=(3.0, 20.0),
                                    psf_sigma=a.true_sigma if a.true_sigma is not None else a.sigma,
                                    noise_sigma=2.0, clutter=a.clutter, seed=1000 + s + 100000 * a.seed)
            rows += run_on_image(img, gt, a.sigma, a.jitter, rng, **fit_kw)
    else:
        for img, gt in load_coco(a.coco, a.images, a.max_images):
            rows += run_on_image(img, gt, a.sigma, a.jitter, rng, tuple(a.dilation), **fit_kw)

    summ = summarize(rows)
    with open(a.out, "w") as f:
        json.dump(dict(args=vars(a), summary=summ), f, indent=2, ensure_ascii=False)
    for k, v in summ.items():
        print(f"{k:9s} n={v['n']:5d}  采纳率={v['accept_rate']:.2f}  "
              f"IoU≥0.75: {v['hit75_before']:.3f}→{v['hit75_after']:.3f}  "
              f"IoU≥0.5: {v['hit50_before']:.3f}→{v['hit50_after']:.3f}  "
              f"中心误差中位数: {v['cerr_med_before']:.2f}→{v['cerr_med_after']:.2f}px")


if __name__ == "__main__":
    main()
