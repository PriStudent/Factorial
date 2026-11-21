"""P1 任务 1 与 2（H2、H6）：测检测器的真实边误差（prior_std）；标定 σ_p 与标注膨胀 Δ。只看 holdout / train_sub，不碰 test。

  prior-std：holdout 预测与 GT 做 IoU≥--iou 的贪心一对一匹配（分数从高到低），按 GT 尺寸档（AI-TOD 面积档）
             统计四条边误差（预测 − GT，像素）的标准差；报告全部匹配与分数≥--score-thr 两种口径。
  calib：    在 train_sub 的 --max-images 张图上，对每个 GT 框（面积档分组）从 GT 框出发做无先验的物理拟合，
             网格扫描 σ_p，取全体拟合残差平方和（按像素数归一）最小者；Δ = psf.fit_dilation（拟合框 vs GT），
             在随机两个半区分别估计，报告差值（Δ 是否稳定，H6）。只统计通过模型选择检验的拟合。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geophys.core_np import metrics, psf  # noqa: E402

BANDS = list(metrics.AITOD_AREA_RANGES.keys())


def band_of(w, h):
    a = w * h
    for name, (lo, hi) in metrics.AITOD_AREA_RANGES.items():
        if lo <= a < hi:
            return name
    return BANDS[-1]


def xywh_to_xyxy(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.c_[b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]


def box_iou(a, b):
    """xyxy 成对 IoU，形状 (len(a), len(b))。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-12)


def match_edge_errors(gt_xyxy, dt_xyxy, dt_scores, iou_thr=0.5):
    """分数从高到低，每个预测匹配 IoU 最大且未被占用、≥iou_thr 的 GT。返回 (边误差 (n,4)，匹配预测的分数，GT 下标)。"""
    if len(gt_xyxy) == 0 or len(dt_xyxy) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    iou = box_iou(dt_xyxy, gt_xyxy)
    taken = np.zeros(len(gt_xyxy), bool)
    errs, scs, gi = [], [], []
    for k in np.argsort(-dt_scores, kind="stable"):
        row = np.where(taken, -1.0, iou[k])
        j = int(np.argmax(row))
        if row[j] >= iou_thr:
            taken[j] = True
            errs.append(dt_xyxy[k] - gt_xyxy[j])
            scs.append(dt_scores[k])
            gi.append(j)
    return np.array(errs).reshape(-1, 4), np.array(scs), np.array(gi, int)


def run_prior_std(args):
    gt = json.load(open(args.gt, encoding="utf-8"))
    preds = json.load(open(args.pred, encoding="utf-8"))
    gby, dby = {}, {}
    for a in gt["annotations"]:
        if a.get("iscrowd", 0):
            continue
        gby.setdefault(a["image_id"], []).append(a["bbox"])
    for d in preds:
        dby.setdefault(d["image_id"], []).append(d)
    rows = {b: [] for b in BANDS}
    for iid, gts in gby.items():
        g = xywh_to_xyxy(gts)
        ds = dby.get(iid, [])
        if not ds:
            continue
        d = xywh_to_xyxy([x["bbox"] for x in ds])
        s = np.array([x["score"] for x in ds])
        e, sc, gi = match_edge_errors(g, d, s, args.iou)
        for k in range(len(e)):
            w, h = g[gi[k], 2] - g[gi[k], 0], g[gi[k], 3] - g[gi[k], 1]
            rows[band_of(w, h)].append(np.r_[e[k], sc[k]])
    out = {}
    for b in BANDS:
        a = np.array(rows[b]).reshape(-1, 5)
        rec = {"n_matched": int(len(a))}
        for tag, sel in (("all", np.ones(len(a), bool)), (f"score_ge_{args.score_thr}", a[:, 4] >= args.score_thr)):
            e = a[sel, :4]
            rec[tag] = {"n": int(len(e)),
                        "edge_std_px": [float(v) for v in e.std(0)] if len(e) > 1 else None,
                        "edge_mean_px": [float(v) for v in e.mean(0)] if len(e) else None,
                        "pooled_std_px": float(e.std()) if len(e) > 1 else None}
        out[b] = rec
    return out


def calib_one(img, boxes, sigma):
    """对一张图中的全部 GT 框，从 GT 框出发做无先验拟合。返回每框 (拟合框, 是否通过, rss, 窗口有效像素数)。"""
    rows = []
    for k, b in enumerate(boxes):
        win, origin = psf.crop_window(img, b)
        if win.shape[0] < 5 or win.shape[1] < 5:
            rows.append((b, False, 0.0, 0.0))
            continue
        mask = psf.neighbor_mask(win.shape, origin, np.delete(boxes, k, 0))
        r = psf.fit_box(win, origin, b, sigma, prior_std=None, mask=mask)
        rows.append((r.box, bool(r.accepted), r.rss, float(mask.sum())))
    return rows


def load_gray(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"), dtype=float)


def run_calib(args):
    gt = json.load(open(args.gt, encoding="utf-8"))
    rng = np.random.default_rng(args.seed)
    gby = {}
    for a in gt["annotations"]:
        if a.get("iscrowd", 0):
            continue
        gby.setdefault(a["image_id"], []).append(a["bbox"])
    imgs = [im for im in gt["images"] if im["id"] in gby]
    pick = rng.permutation(len(imgs))[:args.max_images]
    imgs = [imgs[i] for i in pick]
    half = rng.permutation(len(imgs)) % 2
    cache = {im["id"]: load_gray(os.path.join(args.images, im["file_name"])) for im in imgs}

    def fits(sg):
        for im, hh in zip(imgs, half):
            g = xywh_to_xyxy(gby[im["id"]])
            yield int(hh), g, calib_one(cache[im["id"]], g, sg)

    sig_res, overall = {}, {}
    for sg in args.sigmas:
        rss = {b: 0.0 for b in BANDS}
        pix = {b: 0.0 for b in BANDS}
        acc = {b: 0 for b in BANDS}
        n = {b: 0 for b in BANDS}
        for _, g, rows in fits(sg):
            for gb, (_, ok, r, px) in zip(g, rows):
                b = band_of(gb[2] - gb[0], gb[3] - gb[1])
                n[b] += 1
                if ok:
                    acc[b] += 1
                    rss[b] += r
                    pix[b] += px
        sig_res[str(sg)] = {b: {"n": n[b], "accepted": acc[b],
                                "rss_per_pixel": (rss[b] / pix[b]) if pix[b] else None} for b in BANDS}
        tp = sum(pix.values())
        overall[sg] = sum(rss.values()) / tp if tp else float("inf")
    best = min(args.sigmas, key=lambda s: overall[s])
    dil = {}
    per = {h: {b: ([], []) for b in BANDS} for h in (0, 1)}
    for h, g, rows in fits(best):
        for gb, (box, ok, _, _) in zip(g, rows):
            if ok:
                b = band_of(gb[2] - gb[0], gb[3] - gb[1])
                per[h][b][0].append(box)
                per[h][b][1].append(gb)
    for h in (0, 1):
        dil[f"half{h}"] = {}
        for b in BANDS:
            pb, gbx = per[h][b]
            if pb:
                dx, dy = psf.fit_dilation(np.array(pb), np.array(gbx))
                dil[f"half{h}"][b] = {"n": len(pb), "dx": dx, "dy": dy}
            else:
                dil[f"half{h}"][b] = {"n": 0}
    return {"sigma_grid": args.sigmas, "overall_rss_per_pixel": {str(k): v for k, v in overall.items()},
            "per_sigma": sig_res, "best_sigma_overall": best,
            "n_images": len(imgs), "dilation_by_half": dil}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prior-std", "calib"], required=True)
    p.add_argument("--pred")
    p.add_argument("--gt", required=True)
    p.add_argument("--images")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0, 1.3, 1.7])
    p.add_argument("--max-images", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = run_prior_std(a) if a.mode == "prior-std" else run_calib(a)
    res = {"mode": a.mode, "args": {k: v for k, v in vars(a).items() if k != "out"}, "result": res}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res["result"], indent=1)[:3000])


if __name__ == "__main__":
    main()
