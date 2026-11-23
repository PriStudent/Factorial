"""AP 之外的附加评测：本项目的假设（定位、背景干扰）需要这些量，AP 本身回答不了。

全部是本项目的定义（不是任何官方评测），论文中必须写明定义；定义变化要登记到 STATUS。
  filter_ignore_regions  VisDrone 忽略区域过滤（复现 Dome-DETR 的规则，F20）
  localization_records   一对一匹配后，每个 gt 的 IoU、中心偏移、对数尺度误差、尺寸档
  hit_curve              每个尺寸档 IoU≥t 的命中率（定位—IoU 关系的直接证据，对应 H4/H5）
  error_breakdown        在给定分数阈值下，把检测分成 正确/重复/定位错误/背景，并统计漏检（对应“背景干扰”）
  paired_bootstrap       两个方法在同一图像重采样上的指标差及 95% 置信区间（实验规则要求）
  ir_pd                  红外 Pd：质心距离 < 3 像素（BasicIRSTD@95650c3:metrics.py:47-70 的规则，用框中心代替预测连通域质心）
"""
from __future__ import annotations

import numpy as np

from .np_cocoeval import COCOEvalNP, LastMaxDetAccumulator, box_iou


# ---------------- 忽略区域（F20） ----------------
def ignore_boxes_by_image(gt):
    """与 Dome-DETR coco_eval_visdrone.py:252-269 相同：category_id==0 或 iscrowd==1 或 ignore==1，且 w,h>0。"""
    out = {}
    for a in gt["annotations"]:
        if a.get("category_id") != 0 and a.get("iscrowd", 0) != 1 and a.get("ignore", 0) != 1:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        out.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    return {k: np.array(v, float) for k, v in out.items()}


def filter_ignore_regions(gt, dets, iof_thr=0.5):
    """删除与任一忽略区域 IoF ≥ iof_thr 的检测。IoF = 交集 / 检测面积，面积 clamp ≥ 1e-6（coco_eval_visdrone.py:338-352）。"""
    ign = ignore_boxes_by_image(gt)
    kept = []
    for d in dets:
        boxes = ign.get(d["image_id"])
        if boxes is None:
            kept.append(d)
            continue
        x, y, w, h = d["bbox"]
        b = np.array([x, y, x + w, y + h], float)
        tl = np.maximum(b[None, :2], boxes[:, :2])
        br = np.minimum(b[None, 2:], boxes[:, 2:])
        inter = np.clip(br - tl, 0, None).prod(1)
        area = max(b[2] - b[0], 1e-6) * max(b[3] - b[1], 1e-6)
        if (inter / area).max() < iof_thr:
            kept.append(d)
    return kept


# ---------------- 尺寸档 ----------------
def size_bin(area, params):
    """按 params 的尺寸档（不含 'all'）取 lo ≤ area < hi 的第一档；pycocotools 的档两端都闭，边界上的目标在两档都计，这里只归一档。"""
    for (lo, hi), lbl in zip(params.areaRng[1:], params.areaRngLbl[1:]):
        if lo <= area < hi:
            return lbl
    return params.areaRngLbl[-1]


def count_gt(E: COCOEvalNP):
    n = {}
    for (img, cat), gts in E._gts.items():
        for g in gts:
            if not g.get("iscrowd", 0):
                b = size_bin(g["area"], E.p)
                n[b] = n.get(b, 0) + 1
    return n


# ---------------- 定位记录 ----------------
def _greedy(gts, dts, iou_thr):
    """按分数降序一对一贪心匹配非 crowd gt；返回 [(det_idx, gt_idx, iou)]。"""
    gts = [g for g in gts if not g.get("iscrowd", 0)]
    if not gts or not dts:
        return gts, []
    order = np.argsort([-d["score"] for d in dts], kind="mergesort")
    ious = box_iou([dts[i]["bbox"] for i in order], [g["bbox"] for g in gts], [0] * len(gts))
    used, pairs = set(), []
    for r, di in enumerate(order):
        best, bj = iou_thr, -1
        for j in range(len(gts)):
            if j in used or ious[r, j] < best:
                continue
            best, bj = ious[r, j], j
        if bj >= 0:
            used.add(bj)
            pairs.append((int(di), bj, float(ious[r, bj])))
    return gts, pairs


def localization_records(E: COCOEvalNP, iou_match=0.1, max_det=None):
    md = max_det or E.p.maxDets[-1]
    rec = []
    for key in set(E._gts) | set(E._dts):
        dts = sorted(E._dts.get(key, []), key=lambda d: -d["score"])[:md]
        gts, pairs = _greedy(E._gts.get(key, []), dts, iou_match)
        for di, gj, iou in pairs:
            d, g = dts[di]["bbox"], gts[gj]["bbox"]
            rec.append(dict(image_id=key[0], category_id=key[1], iou=iou, score=dts[di]["score"],
                            dx=(d[0] + d[2] / 2) - (g[0] + g[2] / 2), dy=(d[1] + d[3] / 2) - (g[1] + g[3] / 2),
                            dlogw=float(np.log(max(d[2], 1e-6) / g[2])), dlogh=float(np.log(max(d[3], 1e-6) / g[3])),
                            gt_w=g[2], gt_h=g[3], size_bin=size_bin(gts[gj]["area"], E.p)))
    return rec


def hit_curve(records, n_gt, thrs=(0.5, 0.6, 0.7, 0.75, 0.8, 0.9)):
    """每档：IoU ≥ t 的 gt 比例（分母为该档全部非 crowd gt，未匹配视为 IoU 0）。"""
    out = {}
    for b, n in n_gt.items():
        ious = np.array([r["iou"] for r in records if r["size_bin"] == b])
        out[b] = [float((ious >= t).sum() / n) if n else float("nan") for t in thrs]
    return out


def summarize_localization(records):
    out = {}
    for b in sorted({r["size_bin"] for r in records}):
        rs = [r for r in records if r["size_bin"] == b]
        c = np.hypot([r["dx"] for r in rs], [r["dy"] for r in rs])
        s = np.abs([r["dlogw"] for r in rs] + [r["dlogh"] for r in rs])
        out[b] = dict(n=len(rs), mean_iou=float(np.mean([r["iou"] for r in rs])),
                      center_err_median_px=float(np.median(c)), center_err_p90_px=float(np.percentile(c, 90)),
                      abs_logscale_err_median=float(np.median(s)))
    return out


# ---------------- 误差分解 ----------------
def error_breakdown(gt, dets, score_thr=0.3, iou_tp=0.5, iou_loc=0.1):
    """每图每类、按分数降序处理分数 ≥ score_thr 的检测：
         与未匹配 gt 的 IoU ≥ iou_tp → tp；否则与已匹配 gt 的 IoU ≥ iou_tp → duplicate；
         否则与任一 gt 的最大 IoU ≥ iou_loc → localization；否则 → background。
       与 crowd gt 的 IoU（交/检测面积）≥ iou_tp 的检测不计入任何类。missed = 未匹配的非 crowd gt。"""
    by = {}
    for a in gt["annotations"]:
        by.setdefault((a["image_id"], a["category_id"]), [[], []])[0].append(a)
    for d in dets:
        if d["score"] >= score_thr:
            by.setdefault((d["image_id"], d["category_id"]), [[], []])[1].append(d)
    cats = {c["id"] for c in gt["categories"]}
    out = dict(tp=0, duplicate=0, localization=0, background=0, missed=0)
    for (img, cat), (gts, dts) in by.items():
        if cat not in cats:
            continue
        crowd = [g for g in gts if g.get("iscrowd", 0)]
        real = [g for g in gts if not g.get("iscrowd", 0)]
        matched = np.zeros(len(real), bool)
        for d in sorted(dts, key=lambda x: -x["score"]):
            if crowd and box_iou([d["bbox"]], [g["bbox"] for g in crowd], [1] * len(crowd)).max() >= iou_tp:
                continue
            ious = box_iou([d["bbox"]], [g["bbox"] for g in real], [0] * len(real))[0] if real else np.zeros(0)
            free = np.where(~matched, ious, -1)
            if free.size and free.max() >= iou_tp:
                matched[int(free.argmax())] = True
                out["tp"] += 1
            elif ious.size and ious.max() >= iou_tp:
                out["duplicate"] += 1
            elif ious.size and ious.max() >= iou_loc:
                out["localization"] += 1
            else:
                out["background"] += 1
        out["missed"] += int((~matched).sum())
    return out


# ---------------- 配对自助法 ----------------
def paired_bootstrap(E1: COCOEvalNP, E2: COCOEvalNP, metric="AP", n_boot=1000, seed=0):
    """同一组图像重采样上 metric(E1) − metric(E2) 的分布。返回点估计、95% 区间、≤0 的比例。"""
    return paired_bootstrap_multi(E1, E2, [metric], n_boot, seed)[metric]


def paired_bootstrap_multi(E1: COCOEvalNP, E2: COCOEvalNP, metrics, n_boot=1000, seed=0):
    """多个指标一次完成：每个重采样只 accumulate 一次，所有指标从同一次 summarize 取值。
    与逐个指标调用 paired_bootstrap（每次都用同一 seed 重新生成随机数）抽到的重采样序列相同，结果逐位相同
    （tests/test_eval.py::test_bootstrap_multi_identical）；只是不再对每个指标重复 accumulate。"""
    if E1.img_ids != E2.img_ids:
        raise ValueError("两个评测的图像集合不同，不能配对")
    for E in (E1, E2):
        if E.eval_imgs is None:
            E.evaluate()
    s1, s2 = E1.summarize(), E2.summarize()
    rng = np.random.default_rng(seed)
    ids = np.array(E1.img_ids)
    boots = {m: [] for m in metrics}
    # 指标都只依赖 maxDets[-1] 时用逐位相同的快速 accumulate（np_cocoeval.LastMaxDetAccumulator）
    F1 = LastMaxDetAccumulator(E1)
    if F1.supports(metrics):
        acc1, acc2 = F1.accumulate, LastMaxDetAccumulator(E2).accumulate
    else:
        acc1, acc2 = E1.accumulate, E2.accumulate
    for _ in range(n_boot):
        s = ids[rng.integers(0, len(ids), len(ids))]
        b1, b2 = E1.summarize(acc1(s)), E2.summarize(acc2(s))
        for m in metrics:
            boots[m].append(b1[m] - b2[m])
    out = {}
    for m in metrics:
        b = np.array(boots[m])
        lo, hi = np.percentile(b, [2.5, 97.5])
        out[m] = dict(metric=m, delta=float(s1[m] - s2[m]), ci95=[float(lo), float(hi)],
                      frac_le_0=float((b <= 0).mean()), n_boot=n_boot, seed=seed)
    return out


# ---------------- 红外 Pd ----------------
def ir_pd(gt, dets, score_thr=0.5, dist_thr=3.0):
    """BasicIRSTD 规则：对每个目标（标注顺序），取第一个距离 < 3 的剩余预测（按分数降序）配对并移除。
       目标质心用标注中的 centroid（索引坐标 [列, 行]，irstd_to_coco.py 写入）；没有时用框中心 − 0.5。
       预测位置 = 框中心 − 0.5（换算到索引坐标）。false_per_image = 未配对预测数 / 图像数。"""
    imgs = [im["id"] for im in gt["images"]]
    gts, prs = {}, {}
    for a in gt["annotations"]:
        if a.get("iscrowd", 0):
            continue
        c = a.get("centroid") or [a["bbox"][0] + a["bbox"][2] / 2 - .5, a["bbox"][1] + a["bbox"][3] / 2 - .5]
        gts.setdefault(a["image_id"], []).append(np.array(c, float))
    for d in sorted(dets, key=lambda x: -x["score"]):
        if d["score"] >= score_thr:
            b = d["bbox"]
            prs.setdefault(d["image_id"], []).append(np.array([b[0] + b[2] / 2 - .5, b[1] + b[3] / 2 - .5]))
    n_t = n_d = n_f = 0
    for i in imgs:
        ps = list(prs.get(i, []))
        for c in gts.get(i, []):
            n_t += 1
            for m, q in enumerate(ps):
                if np.linalg.norm(q - c) < dist_thr:
                    n_d += 1
                    del ps[m]
                    break
        n_f += len(ps)
    return dict(Pd=n_d / n_t if n_t else float("nan"), targets=n_t, detected=n_d,
                false_per_image=n_f / len(imgs) if imgs else float("nan"))
