"""COCO 风格框评测的 NumPy 参考实现（不依赖 pycocotools / faster_coco_eval）。

用途：
  1. 在任何环境都能评测、能写单元测试；
  2. 与 GPU 环境中的 faster_coco_eval(_aitod) 互相核对（两套独立实现必须一致，DATA_PROTOCOL 第 6 节）；
  3. 逐图缓存匹配结果，使配对自助法（重采样图像）只需重做累积，不必重做匹配。

语义逐条对应 cocodataset/cocoapi@8c9bcc3:PythonAPI/pycocotools/cocoeval.py 与
jwwangchn/cocoapi-aitod@44a230a:aitodpycocotools/aitodpycocotools/cocoeval.py（两者的 evaluateImg/accumulate 相同）：
  - gt 的 ignore 只由 iscrowd 决定（_prepare 中 `gt['ignore'] = 'iscrowd' in gt and gt['iscrowd']`，原文 115 行）
  - gt 面积用标注的 area 字段；检测面积用 w*h（loadRes）
  - 检测按分数降序（稳定排序）截断到 maxDets[-1]；与 crowd gt 的 IoU = 交集 / 检测面积
  - 贪心匹配：初始阈值 min(t, 1-1e-10)；已匹配的非 crowd gt 跳过；已有非忽略匹配时遇到忽略 gt 停止
  - 未匹配且面积超出范围的检测被忽略
  - 101 点插值精度，precision 从右向左取最大，searchsorted(side='left')
tests/test_eval.py 直接加载上述两份原始 cocoeval.py（仅把 C 扩展 mask.iou 换成本文件的 box_iou）逐元素比对。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Params:
    iouThrs: np.ndarray = field(default_factory=lambda: np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True))
    recThrs: np.ndarray = field(default_factory=lambda: np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True))
    maxDets: list = field(default_factory=lambda: [1, 10, 100])
    areaRng: list = field(default_factory=lambda: [[0 ** 2, 1e5 ** 2], [0 ** 2, 32 ** 2], [32 ** 2, 96 ** 2], [96 ** 2, 1e5 ** 2]])
    areaRngLbl: list = field(default_factory=lambda: ["all", "small", "medium", "large"])


def params_aitod():
    """cocoapi-aitod@44a230a cocoeval.py:688-691 的默认参数（AI-TOD 官方评测）。"""
    return Params(maxDets=[1, 100, 1500],
                  areaRng=[[0 ** 2, 1e5 ** 2], [0 ** 2, 8 ** 2], [8 ** 2, 16 ** 2], [16 ** 2, 32 ** 2], [32 ** 2, 1e5 ** 2]],
                  areaRngLbl=["all", "verytiny", "tiny", "small", "medium"])


def params_visdrone():
    """Dome-DETR@2dde3bc src/data/dataset/coco_eval_visdrone.py:27-34（F20）。"""
    return Params(maxDets=[1, 10, 100, 500])


def params_visdrone_sizebands():
    """P3-1: VisDrone maxDets with the AI-TOD size bands, so the H9 rule on AP_verytiny can be applied unchanged."""
    return Params(maxDets=params_visdrone().maxDets, areaRng=params_aitod().areaRng, areaRngLbl=params_aitod().areaRngLbl)


def box_iou(d, g, iscrowd):
    """d: (D,4) xywh, g: (G,4) xywh, iscrowd: (G,) → (D,G)。与 pycocotools maskUtils.iou 对框的定义相同。"""
    d = np.asarray(d, float).reshape(-1, 4)
    g = np.asarray(g, float).reshape(-1, 4)
    if len(d) == 0 or len(g) == 0:
        return np.zeros((len(d), len(g)))
    iscrowd = np.asarray(iscrowd, bool).reshape(-1)
    dx2, dy2 = d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
    gx2, gy2 = g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
    iw = np.minimum(dx2[:, None], gx2[None]) - np.maximum(d[:, None, 0], g[None, :, 0])
    ih = np.minimum(dy2[:, None], gy2[None]) - np.maximum(d[:, None, 1], g[None, :, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    ad = (d[:, 2] * d[:, 3])[:, None]
    ag = (g[:, 2] * g[:, 3])[None]
    union = np.where(iscrowd[None], ad, ad + ag - inter)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out


class COCOEvalNP:
    """gt: COCO 字典；dets: [{image_id, category_id, bbox(xywh), score}]。"""

    def __init__(self, gt: dict, dets: list, params: Params | None = None):
        self.p = params or Params()
        self.p.maxDets = sorted(self.p.maxDets)
        self.img_ids = sorted(im["id"] for im in gt["images"])
        self.cat_ids = sorted(c["id"] for c in gt["categories"])
        known = set(self.img_ids)
        bad = {d["image_id"] for d in dets} - known
        if bad:
            raise ValueError(f"检测结果含 gt 中不存在的 image_id（示例 {sorted(bad)[:3]}）")
        self._gts, self._dts = defaultdict(list), defaultdict(list)
        cats = set(self.cat_ids)
        for a in gt["annotations"]:
            if a["category_id"] in cats:
                self._gts[a["image_id"], a["category_id"]].append(a)
        for i, d in enumerate(dets):
            b = d["bbox"]
            self._dts[d["image_id"], d["category_id"]].append(
                dict(d, id=i + 1, area=b[2] * b[3]))
        self.eval_imgs = None

    # ---------- 逐图匹配 ----------
    def _eval_img(self, img, cat, a_rng, max_det):
        gt, dt = self._gts.get((img, cat), []), self._dts.get((img, cat), [])
        if not gt and not dt:
            return None
        T = len(self.p.iouThrs)
        g_ign = np.array([int(bool(g.get("iscrowd", 0))) or int(g["area"] < a_rng[0] or g["area"] > a_rng[1])
                          for g in gt], dtype=int)
        gtind = np.argsort(g_ign, kind="mergesort")
        gt = [gt[i] for i in gtind]
        g_ign = g_ign[gtind]
        dtind = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in dtind[:max_det]]
        iscrowd = [int(bool(g.get("iscrowd", 0))) for g in gt]
        ious = box_iou([d["bbox"] for d in dt], [g["bbox"] for g in gt], iscrowd)
        G, D = len(gt), len(dt)
        gtm = np.zeros((T, G), dtype=int)       # 匹配到的检测序号 +1
        dtm = np.zeros((T, D), dtype=int)       # 匹配到的 gt 序号 +1
        dt_ig = np.zeros((T, D), dtype=bool)
        dt_iou = np.zeros((T, D))
        if G and D:
            for t, thr in enumerate(self.p.iouThrs):
                for di in range(D):
                    iou, m = min(thr, 1 - 1e-10), -1
                    for gi in range(G):
                        if gtm[t, gi] > 0 and not iscrowd[gi]:
                            continue
                        if m > -1 and g_ign[m] == 0 and g_ign[gi] == 1:
                            break
                        if ious[di, gi] < iou:
                            continue
                        iou, m = ious[di, gi], gi
                    if m == -1:
                        continue
                    dt_ig[t, di] = bool(g_ign[m])
                    dtm[t, di] = m + 1
                    gtm[t, m] = di + 1
                    dt_iou[t, di] = iou
        out_rng = np.array([d["area"] < a_rng[0] or d["area"] > a_rng[1] for d in dt], dtype=bool)
        dt_ig = dt_ig | ((dtm == 0) & out_rng[None])
        return dict(dtScores=np.array([d["score"] for d in dt]), dtMatched=dtm > 0, dtIgnore=dt_ig,
                    gtIgnore=g_ign.astype(bool), dtm=dtm, gtm=gtm, ious=ious, gt=gt, dt=dt, dt_iou=dt_iou)

    def evaluate(self):
        md = self.p.maxDets[-1]
        self.eval_imgs = {(k, a, i): self._eval_img(i, k, rng, md)
                          for k in self.cat_ids for a, rng in enumerate(self.p.areaRng) for i in self.img_ids}
        return self

    # ---------- 累积（可对图像重采样） ----------
    def accumulate(self, img_sample=None):
        """img_sample: 图像 id 序列（可重复，用于自助法）；None 表示全部图像各一次。

        精度包络（右侧累计最大）与按召回阈值取值都向量化（2026-11-23，H12 步骤 0b）。与原来的逐元素循环
        （保留为 _accumulate_loop）逐位相同：max 与按下标取值都是精确运算，除法逐元素不变
        （tests/test_eval.py::test_accumulate_vectorized_identical；benchmark：experiments/bench_accumulate.py）。"""
        return self._accumulate(img_sample, vectorized=True)

    def _accumulate_loop(self, img_sample=None):
        """原实现（逐个检测的 Python 循环），只用于核对向量化版本。"""
        return self._accumulate(img_sample, vectorized=False)

    def _accumulate(self, img_sample, vectorized):
        if self.eval_imgs is None:
            self.evaluate()
        p = self.p
        imgs = self.img_ids if img_sample is None else list(img_sample)
        T, R, K, A, M = len(p.iouThrs), len(p.recThrs), len(self.cat_ids), len(p.areaRng), len(p.maxDets)
        precision = -np.ones((T, R, K, A, M))
        recall = -np.ones((T, K, A, M))
        for k, cat in enumerate(self.cat_ids):
            for a in range(A):
                E = [self.eval_imgs[cat, a, i] for i in imgs]
                E = [e for e in E if e is not None]
                if not E:
                    continue
                g_ign = np.concatenate([e["gtIgnore"] for e in E])
                npig = int(np.count_nonzero(~g_ign))
                if npig == 0:
                    continue
                for m, max_det in enumerate(p.maxDets):
                    scores = np.concatenate([e["dtScores"][:max_det] for e in E])
                    inds = np.argsort(-scores, kind="mergesort")
                    dtm = np.concatenate([e["dtMatched"][:, :max_det] for e in E], axis=1)[:, inds]
                    dig = np.concatenate([e["dtIgnore"][:, :max_det] for e in E], axis=1)[:, inds]
                    tps = dtm & ~dig
                    fps = ~dtm & ~dig
                    tp_sum = np.cumsum(tps, axis=1).astype(float)
                    fp_sum = np.cumsum(fps, axis=1).astype(float)
                    if vectorized:
                        nd = tp_sum.shape[1]
                        rc_all = tp_sum / npig
                        pr_all = tp_sum / (fp_sum + tp_sum + np.spacing(1))
                        recall[:, k, a, m] = rc_all[:, -1] if nd else 0
                        if nd:
                            env = np.maximum.accumulate(pr_all[:, ::-1], axis=1)[:, ::-1]
                        for t in range(T):
                            q = np.zeros(R)
                            if nd:
                                idx = np.searchsorted(rc_all[t], p.recThrs, side="left")
                                ok = idx < nd           # idx 单调不减：第一个越界之后全部越界，与原循环的 break 相同
                                q[ok] = env[t, idx[ok]]
                            precision[t, :, k, a, m] = q
                        continue
                    for t in range(T):
                        tp, fp = tp_sum[t], fp_sum[t]
                        nd = len(tp)
                        rc = tp / npig
                        pr = tp / (fp + tp + np.spacing(1))
                        recall[t, k, a, m] = rc[-1] if nd else 0
                        pr = pr.tolist()
                        for i in range(nd - 1, 0, -1):
                            if pr[i] > pr[i - 1]:
                                pr[i - 1] = pr[i]
                        q = np.zeros(R)
                        idx = np.searchsorted(rc, p.recThrs, side="left")
                        for ri, pi in enumerate(idx):
                            if pi < nd:
                                q[ri] = pr[pi]
                            else:
                                break
                        precision[t, :, k, a, m] = q
        return dict(precision=precision, recall=recall)

    # ---------- 汇总为命名指标 ----------
    def summarize(self, acc=None):
        acc = acc or self.accumulate()
        p = self.p
        out = {}

        def ap(iou=None, area="all", md=None):
            s = acc["precision"]
            if iou is not None:
                t = np.where(np.isclose(p.iouThrs, iou))[0]
                s = s[t]
            s = s[:, :, :, p.areaRngLbl.index(area), p.maxDets.index(md or p.maxDets[-1])]
            v = s[s > -1]
            return float(v.mean()) if v.size else -1.0

        def ar(area="all", md=None):
            s = acc["recall"][:, :, p.areaRngLbl.index(area), p.maxDets.index(md or p.maxDets[-1])]
            v = s[s > -1]
            return float(v.mean()) if v.size else -1.0

        out["AP"], out["AP50"], out["AP75"] = ap(), ap(.5), ap(.75)
        for lbl in p.areaRngLbl[1:]:
            out[f"AP_{lbl}"] = ap(area=lbl)
        for md in p.maxDets:
            out[f"AR@{md}"] = ar(md=md)
        for lbl in p.areaRngLbl[1:]:
            out[f"AR_{lbl}"] = ar(area=lbl)
        return out


class LastMaxDetAccumulator:
    """自助法专用的 accumulate：只算 maxDets[-1] 这一列（AP*、AR@<最大>、AR_<档> 都只用这一列），与
    COCOEvalNP.accumulate 在这一列上**逐位相同**，其余列保持 -1。

    为什么相同（tests/test_eval.py::test_last_maxdet_accumulator_identical）：
      1. 对所有 IoU 阈值都被忽略的检测（tp、fp 全为 False）不改变 tp/fp 累计和；它的精度值等于前一个检测的精度
         （或在最前面时为 0），所以不改变任何保留检测处的“右侧累计最大”，按召回阈值取值时也不会被选中
         （它的召回与前一个相同，searchsorted 取第一个达到阈值的位置）；因此预先删除它们，结果不变。
      2. 每图的检测在预计算时按原顺序截断到 maxDets[-1] 再删除；重采样时按样本顺序拼接，保留的检测相对顺序
         与原拼接相同，稳定排序（mergesort）后相对顺序也相同。
      3. npig = 样本中各图非忽略 gt 数之和（重复的图重复计数），与原实现拼接 gtIgnore 后计数相同。
    预计算一次（对每个类别 × 面积档 × 图像），之后每次重采样只做向量化的拼接、排序、累计和。"""

    def __init__(self, E: "COCOEvalNP"):
        if E.eval_imgs is None:
            E.evaluate()
        self.p, self.cat_ids, self.img_ids = E.p, list(E.cat_ids), list(E.img_ids)
        self.pos = {i: j for j, i in enumerate(self.img_ids)}
        md, n = self.p.maxDets[-1], len(self.img_ids)
        self.cells = {}
        for k, cat in enumerate(self.cat_ids):
            for a in range(len(self.p.areaRng)):
                sc, tp, fp = [], [], []
                cnt, npg = np.zeros(n, np.int64), np.zeros(n, np.int64)
                for j, i in enumerate(self.img_ids):
                    e = E.eval_imgs[cat, a, i]
                    if e is None:
                        continue
                    npg[j] = np.count_nonzero(~e["gtIgnore"])
                    dtm, dig = e["dtMatched"][:, :md], e["dtIgnore"][:, :md]
                    t, f = dtm & ~dig, ~dtm & ~dig
                    keep = (t | f).any(axis=0)
                    cnt[j] = int(keep.sum())
                    if cnt[j]:
                        sc.append(e["dtScores"][:md][keep])
                        tp.append(t[:, keep])
                        fp.append(f[:, keep])
                if npg.sum() == 0:                       # 任何重采样的 npig 都是 0 → 原实现留 -1
                    continue
                T = len(self.p.iouThrs)
                off = np.zeros(n + 1, np.int64)
                off[1:] = np.cumsum(cnt)
                self.cells[k, a] = dict(
                    scores=np.concatenate(sc) if sc else np.zeros(0),
                    tp=np.concatenate(tp, axis=1) if tp else np.zeros((T, 0), bool),
                    fp=np.concatenate(fp, axis=1) if fp else np.zeros((T, 0), bool),
                    off=off, cnt=cnt, npg=npg)

    def accumulate(self, img_sample=None):
        p = self.p
        T, R, K, A, M = len(p.iouThrs), len(p.recThrs), len(self.cat_ids), len(p.areaRng), len(p.maxDets)
        precision = -np.ones((T, R, K, A, M))
        recall = -np.ones((T, K, A, M))
        pos = np.arange(len(self.img_ids)) if img_sample is None else np.array([self.pos[i] for i in img_sample], np.int64)
        m = M - 1
        for (k, a), c in self.cells.items():
            npig = int(c["npg"][pos].sum())
            if npig == 0:
                continue
            cnt = c["cnt"][pos]
            nd = int(cnt.sum())
            if nd:
                starts = c["off"][pos]
                idx = np.repeat(starts - (np.cumsum(cnt) - cnt), cnt) + np.arange(nd)   # 按样本顺序拼接各图的区段
                g = idx[np.argsort(-c["scores"][idx], kind="mergesort")]
                tp_sum = np.cumsum(c["tp"][:, g], axis=1, dtype=np.float64)
                fp_sum = np.cumsum(c["fp"][:, g], axis=1, dtype=np.float64)
                rc_all = tp_sum / npig
                pr_all = tp_sum / (fp_sum + tp_sum + np.spacing(1))
                recall[:, k, a, m] = rc_all[:, -1]
                env = np.maximum.accumulate(pr_all[:, ::-1], axis=1)[:, ::-1]
                for t in range(T):
                    q = np.zeros(R)
                    ix = np.searchsorted(rc_all[t], p.recThrs, side="left")
                    ok = ix < nd
                    q[ok] = env[t, ix[ok]]
                    precision[t, :, k, a, m] = q
            else:
                recall[:, k, a, m] = 0
                precision[:, :, k, a, m] = 0
        return dict(precision=precision, recall=recall)

    def supports(self, metrics):
        """这些指标是否只依赖 maxDets[-1] 一列（AR@1、AR@100 等不是）。"""
        last = f"AR@{self.p.maxDets[-1]}"
        return all(not mm.startswith("AR@") or mm == last for mm in metrics)
