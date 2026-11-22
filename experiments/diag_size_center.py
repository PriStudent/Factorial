"""诊断实验（H8，PROTOCOL v2）：极小目标的定位损失来自尺寸还是中心？检测器预测的尺寸是否携带超出类别先验的信息？

不训练。输入一份预测文件，输出若干改写后的预测文件（每个变体一个），由 `python -m eval.evaluate` 分别评测。
变体（只改 bbox，分数、类别、框的数量都不变）：
  original       原样复制（同一流程下的对照）
  oracle_size    与 gt 贪心匹配（IoU ≥ 0.1，按分数降序、一对一，与 eval/extras.localization_records 相同）的预测：
                 中心不变，宽高换成 gt 的宽高；未匹配的预测不变。= “尺寸完全正确”时的上界
  oracle_center  匹配的预测：宽高不变，中心换成 gt 中心。= “中心完全正确”时的上界
  class_prior    预测框边长 sqrt(w·h) < --apply-below 的预测：中心不变，宽高换成该类别的先验
                 （--prior-gt 中边长 < --apply-below 的 gt 的 log w、log h 中位数）。不看测试 gt
  image_consensus 同上的小预测：宽高换成同图同类、分数 ≥ --peer-score 的其他预测（不含自身）的 log 宽高分数加权中位数；
                 同伴少于 --min-peers 个则不变。不看测试 gt
两个 oracle 变体用测试 gt，只用于分解“误差在哪里”，不是方法。

另外输出尺寸信息统计（size_information）：对匹配对，按 gt 尺寸档比较
  var_prior    = Var(log gt_w − 类别先验 log w)      （只知道类别时的残差方差）
  var_detector = Var(log gt_w − log pred_w)           （用检测器预测尺寸的残差方差）
  ratio = var_detector / var_prior；ratio ≥ 1 表示该档上检测器的宽度预测不比类别先验更接近 gt（h 同理）。
  注意：匹配对是 IoU ≥ 0.1 的选择样本，有选择偏差；未匹配的 gt 不进入统计。

  python scripts/run.py --phase P1 --hypothesis H8 --seed 0 --note "holdout ..." -- python experiments/diag_size_center.py \\
      --gt <holdout.json> --pred <predictions_holdout.json> --prior-gt <train_sub.json> --out {out}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.extras import _greedy  # noqa: E402
from eval.np_cocoeval import params_aitod, params_visdrone  # noqa: E402

VARIANTS = ("original", "oracle_size", "oracle_center", "oracle_both", "class_prior", "image_consensus")
# oracle_both（2026-11-22 在 H8 结果之后加入，不属于 H8 预登记）：匹配预测直接换成 gt 框 = “定位完全正确”时 AP 的上界；
# 与 original 的差距 = 定位能挽回的全部；与 1 的差距 = 漏检、误检、排序（分数）造成的、定位改不了的部分。


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wmedian(x, w):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def class_priors(prior_gt, apply_below):
    by = defaultdict(lambda: ([], []))
    for a in prior_gt["annotations"]:
        w, h = a["bbox"][2], a["bbox"][3]
        if a.get("iscrowd", 0) or w <= 0 or h <= 0 or np.sqrt(w * h) >= apply_below:
            continue
        by[a["category_id"]][0].append(np.log(w))
        by[a["category_id"]][1].append(np.log(h))
    return {c: (float(np.median(lw)), float(np.median(lh)), len(lw)) for c, (lw, lh) in by.items()}


def match(gt, dets, max_det):
    """返回 {预测在 dets 中的下标: gt 标注}。分组与排序与 localization_records 相同。"""
    gts = defaultdict(list)
    for a in gt["annotations"]:
        gts[(a["image_id"], a["category_id"])].append(a)
    groups = defaultdict(list)
    for i, d in enumerate(dets):
        groups[(d["image_id"], d["category_id"])].append(i)
    out = {}
    for key, idx in groups.items():
        idx = sorted(idx, key=lambda i: -dets[i]["score"])[:max_det]
        sub = [dets[i] for i in idx]
        g, pairs = _greedy(gts.get(key, []), sub, 0.1)
        for di, gj, _ in pairs:
            out[idx[di]] = g[gj]
    return out


def _set_size(b, lw, lh):
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    w, h = float(np.exp(lw)), float(np.exp(lh))
    return [cx - w / 2, cy - h / 2, w, h]


def make_variant(name, dets, matched, priors, apply_below, peer_score, min_peers):
    out = [dict(d, bbox=list(d["bbox"])) for d in dets]
    n_changed = 0
    if name == "original":
        return out, 0
    if name in ("oracle_size", "oracle_center", "oracle_both"):
        for i, g in matched.items():
            b, gb = out[i]["bbox"], g["bbox"]
            if name == "oracle_both":
                out[i]["bbox"] = list(map(float, gb))
            elif name == "oracle_size":
                out[i]["bbox"] = _set_size(b, np.log(gb[2]), np.log(gb[3]))
            else:
                gcx, gcy = gb[0] + gb[2] / 2, gb[1] + gb[3] / 2
                out[i]["bbox"] = [gcx - b[2] / 2, gcy - b[3] / 2, b[2], b[3]]
            n_changed += 1
        return out, n_changed
    small = [i for i, d in enumerate(dets) if d["bbox"][2] > 0 and d["bbox"][3] > 0
             and np.sqrt(d["bbox"][2] * d["bbox"][3]) < apply_below]
    if name == "class_prior":
        for i in small:
            p = priors.get(dets[i]["category_id"])
            if p is None:
                continue
            out[i]["bbox"] = _set_size(dets[i]["bbox"], p[0], p[1])
            n_changed += 1
        return out, n_changed
    if name == "image_consensus":
        peers = defaultdict(list)
        for i, d in enumerate(dets):
            if d["score"] >= peer_score and d["bbox"][2] > 0 and d["bbox"][3] > 0:
                peers[(d["image_id"], d["category_id"])].append(i)
        for i in small:
            ps = [j for j in peers.get((dets[i]["image_id"], dets[i]["category_id"]), []) if j != i]
            if len(ps) < min_peers:
                continue
            ws = [dets[j]["score"] for j in ps]
            lw = _wmedian([np.log(dets[j]["bbox"][2]) for j in ps], ws)
            lh = _wmedian([np.log(dets[j]["bbox"][3]) for j in ps], ws)
            out[i]["bbox"] = _set_size(dets[i]["bbox"], lw, lh)
            n_changed += 1
        return out, n_changed
    raise ValueError(name)


def size_information(dets, matched, params, prior_gt):
    """按 gt 尺寸档：var_prior（类别先验在 prior_gt 的同档内取 log 中位数）与 var_detector。"""
    def band(area):
        for (lo, hi), lbl in zip(params.areaRng[1:], params.areaRngLbl[1:]):
            if lo <= area < hi:
                return lbl
        return params.areaRngLbl[-1]
    pri = defaultdict(lambda: ([], []))
    for a in prior_gt["annotations"]:
        w, h = a["bbox"][2], a["bbox"][3]
        if a.get("iscrowd", 0) or w <= 0 or h <= 0:
            continue
        k = (band(a["area"]), a["category_id"])
        pri[k][0].append(np.log(w))
        pri[k][1].append(np.log(h))
    med = {k: (np.median(v[0]), np.median(v[1])) for k, v in pri.items()}
    res = defaultdict(lambda: dict(rp_w=[], rd_w=[], rp_h=[], rd_h=[]))
    for i, g in matched.items():
        gw, gh = g["bbox"][2], g["bbox"][3]
        pw, ph = dets[i]["bbox"][2], dets[i]["bbox"][3]
        if gw <= 0 or gh <= 0 or pw <= 0 or ph <= 0:
            continue
        b = band(g["area"])
        m = med.get((b, g["category_id"]))
        if m is None:
            continue
        r = res[b]
        r["rp_w"].append(np.log(gw) - m[0]); r["rd_w"].append(np.log(gw) - np.log(pw))
        r["rp_h"].append(np.log(gh) - m[1]); r["rd_h"].append(np.log(gh) - np.log(ph))
    out = {}
    for b, r in res.items():
        vp_w, vd_w = float(np.var(r["rp_w"])), float(np.var(r["rd_w"]))
        vp_h, vd_h = float(np.var(r["rp_h"])), float(np.var(r["rd_h"]))
        out[b] = dict(n=len(r["rp_w"]), var_prior_w=vp_w, var_detector_w=vd_w, ratio_w=vd_w / vp_w if vp_w > 0 else None,
                      var_prior_h=vp_h, var_detector_h=vd_h, ratio_h=vd_h / vp_h if vp_h > 0 else None)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--prior-gt", required=True, help="类别先验只来自这里（训练划分），不得用测试 gt")
    p.add_argument("--params", choices=["aitod", "visdrone"], default="aitod")
    p.add_argument("--apply-below", type=float, default=16.0, help="class_prior / image_consensus 只改预测边长小于此值的框")
    p.add_argument("--peer-score", type=float, default=0.3)
    p.add_argument("--min-peers", type=int, default=3)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--seed", type=int, default=0, help="本实验无随机性；为符合实验规则而保留")
    p.add_argument("--pred-dir", help="改写后的预测文件写到这里（默认与 --out 同目录）；test 集的预测每份约 2 GB，"
                   "放到数据盘的 work/ 下，文件 sha256 记入 metrics.json，评测时 eval.evaluate 也会记录")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    params = params_aitod() if a.params == "aitod" else params_visdrone()
    gt = json.load(open(a.gt, encoding="utf-8"))
    dets = json.load(open(a.pred, encoding="utf-8"))
    prior_gt = json.load(open(a.prior_gt, encoding="utf-8"))
    priors = class_priors(prior_gt, a.apply_below)
    matched = match(gt, dets, params.maxDets[-1])
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    pred_dir = os.path.join(os.path.abspath(a.pred_dir), os.path.basename(out_dir)) if a.pred_dir else out_dir  # 每个运行一个子目录（实验 ID）
    os.makedirs(pred_dir, exist_ok=True)
    res = dict(args=vars(a), n_pred=len(dets), n_matched=len(matched),
               class_priors={str(c): dict(log_w=v[0], log_h=v[1], n=v[2]) for c, v in priors.items()},
               variants={})
    for v in a.variants:
        mod, n = make_variant(v, dets, matched, priors, a.apply_below, a.peer_score, a.min_peers)
        path = os.path.join(pred_dir, f"pred_{v}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(mod, f)
        res["variants"][v] = dict(file=os.path.basename(path), path=path.replace("\\", "/"), sha256=_sha256(path), n_changed=n)
        print(v, "changed", n, flush=True)
    res["size_information"] = size_information(dets, matched, params, prior_gt)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res["size_information"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
