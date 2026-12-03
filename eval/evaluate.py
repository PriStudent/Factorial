"""统一评测入口：所有方法（基线与本方法）的预测文件都用它评测，论文中的数字都来自它的输出。

  python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "test" -- \\
      python -m eval.evaluate --dataset aitodv2 --pred outputs/<测试实验ID>/predictions_test.json --out {out}

预测文件：COCO 结果列表 [{image_id, category_id, bbox(xywh, 原图像素), score}]（export_eval.py 导出的格式）。
后端：
  np      本项目的 NumPy 参考实现（eval/np_cocoeval.py，已与官方 cocoeval.py 逐元素比对）
  faster  faster_coco_eval / faster_coco_eval_aitod（Dome-DETR 使用的库；只在 GPU 环境中有）
  both    两者都跑，precision 数组不一致即失败（P0 必须用 both）
数据集协议见 docs/data/DATA_PROTOCOL.md 第 5 节；SODA-D、TinyPerson 不在此评测（用各自官方工具）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

from . import extras
from .np_cocoeval import COCOEvalNP, params_aitod, params_visdrone, params_visdrone_sizebands

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {
    # 名称: (默认 gt 路径（相对数据根）, 参数, 是否过滤忽略区域, 是否红外)
    "aitodv2": ("coco/aitodv2/annotations/test.json", params_aitod, False, False),
    "visdrone": ("coco/visdrone/annotations/test.json", params_visdrone, True, False),
    # P3-1 (docs/phases/P3_inference_loop_ir.md): same gt and ignore filter as "visdrone", AI-TOD size bands
    "visdrone_sizebands": ("coco/visdrone/annotations/test.json", params_visdrone_sizebands, True, False),
    "sirst": ("coco/sirst/annotations/test.json", params_aitod, False, True),
    "nudt_sirst": ("coco/nudt_sirst/annotations/test.json", params_aitod, False, True),
    "irstd1k": ("coco/irstd1k/annotations/test.json", params_aitod, False, True),
    "holdout_aitodv2": ("coco/aitodv2/annotations/holdout.json", params_aitod, False, False),
    # VisDrone 受控协议的留出集（调参用，351 张）；与 visdrone 测试评测相同的忽略区域过滤（D-VIS-1）
    "holdout_visdrone": ("coco/visdrone/annotations/holdout.json", params_visdrone, True, False),
    # H10 训练图像探针（train_sub 中 701 张，scripts/data/make_probe.py）；只用于诊断
    "train_probe_aitodv2": ("work/aitodv2/train_probe.json", params_aitod, False, False),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    """相对项目根的路径；数据在另一个盘符时（Windows）无相对路径，记绝对路径。"""
    try:
        return os.path.relpath(path, ROOT).replace("\\", "/")
    except ValueError:
        return os.path.abspath(path).replace("\\", "/")


def run_faster(gt, gt_path, dets, params, aitod):
    """用 faster_coco_eval(_aitod) 计算 precision；返回 (precision 或 None, 实际参数, 说明, gt id 平移量)。

    pycocotools 一系（faster_coco_eval 同样）用 gt 的 id 记录匹配，id 0 被当成“未匹配”：匹配到它的检测记成误检、
    它本身记成漏检。AI-TOD-v2 的标注 id 从 0 开始。NumPy 实现记的是序号，不受影响。指标与 id 的取值无关，
    所以 id ≤ 0 时在临时副本里整体平移，使最小 id 为 1（数据文件不改）。"""
    try:
        if aitod:
            from faster_coco_eval_aitod import COCO, COCOeval_faster
        else:
            from faster_coco_eval import COCO, COCOeval_faster
    except ImportError as e:
        return None, None, f"未安装：{e}", 0
    ids = [a["id"] for a in gt["annotations"]]
    shift = 1 - min(ids) if ids and min(ids) <= 0 else 0
    if shift:
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "gt.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(dict(gt, annotations=[dict(a, id=a["id"] + shift) for a in gt["annotations"]]), f)
            gt = COCO(p)
    else:
        gt = COCO(gt_path)
    dt = gt.loadRes(dets) if dets else COCO()
    E = COCOeval_faster(gt, dt, iouType="bbox", print_function=print, separate_eval=True)
    lib_default = dict(areaRng=[list(map(float, a)) for a in E.params.areaRng], maxDets=list(E.params.maxDets))
    if not aitod:   # VisDrone：与 Dome-DETR VisdroneCOCOeval_faster 一样显式设置（F20）
        E.params.maxDets = list(params.maxDets)
        E.params.areaRng = [list(a) for a in params.areaRng]
    E.evaluate()
    E.accumulate()
    prec = getattr(E, "eval", {}).get("precision") if isinstance(getattr(E, "eval", None), dict) else None
    return (np.asarray(prec) if prec is not None else None), lib_default, "ok", shift


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--gt", help="默认取 DATASETS 中的规范路径")
    p.add_argument("--backend", choices=["np", "faster", "both"], default="np")
    p.add_argument("--score-thr", type=float, default=0.3, help="误差分解与 Pd 的分数阈值（须在留出集上选定后固定）")
    p.add_argument("--restrict-pred-to-gt", action="store_true",
                   help="H14-B section 13.8: drop predictions whose image_id is not in the GT before evaluation; needed when --gt is a subset. "
                        "Default off keeps the strict COCOEvalNP check on image_id typos.")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    gt_rel, pfn, ignore, ir = DATASETS[a.dataset]
    data_root = os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data"))
    gt_path = a.gt or os.path.join(data_root, gt_rel)
    gt = json.load(open(gt_path, encoding="utf-8"))
    dets = json.load(open(a.pred, encoding="utf-8"))
    n_raw = len(dets)
    n_pred_dropped_oog = 0
    if a.restrict_pred_to_gt:
        gt_ids = {int(im["id"]) for im in gt["images"]}
        kept = [d for d in dets if int(d["image_id"]) in gt_ids]
        n_pred_dropped_oog = len(dets) - len(kept)
        dets = kept
    if ignore:
        dets = extras.filter_ignore_regions(gt, dets, 0.5)
    params = pfn()
    res = dict(dataset=a.dataset, gt=rel(gt_path), gt_sha256=sha256(gt_path),
               pred=rel(a.pred), pred_sha256=sha256(a.pred),
               n_images=len(gt["images"]), n_pred_raw=n_raw,
               restrict_pred_to_gt=bool(a.restrict_pred_to_gt), n_pred_dropped_oog=int(n_pred_dropped_oog),
               n_pred_after_ignore_filter=len(dets),
               params=dict(maxDets=params.maxDets, areaRng=params.areaRng, areaRngLbl=params.areaRngLbl),
               score_thr=a.score_thr, backend=a.backend)
    fail = []

    E = COCOEvalNP(gt, dets, params).evaluate()
    acc = E.accumulate()
    res["metrics"] = E.summarize(acc)
    if a.backend in ("faster", "both"):
        prec, lib_default, note, shift = run_faster(gt, gt_path, dets, params,
                                                    aitod=(params.areaRngLbl[1] == "verytiny"))
        res["faster"] = dict(note=note, lib_default_params=lib_default, gt_id_shift=shift)
        if note != "ok":
            fail.append(f"faster 后端不可用：{note}")
        else:
            if params.areaRngLbl[1] == "verytiny" and lib_default and \
                    [list(map(float, x)) for x in params.areaRng] != lib_default["areaRng"]:
                fail.append(f"faster_coco_eval_aitod 默认 areaRng {lib_default['areaRng']} 与 AI-TOD 官方不同（Q-EVAL-2）")
            if prec is None:
                res["faster"]["precision_compared"] = "库未暴露 eval['precision']，未比较"
            else:
                same = prec.shape == acc["precision"].shape and np.allclose(prec, acc["precision"], atol=1e-6)
                res["faster"]["precision_equal"] = bool(same)
                if not same:
                    fail.append("两套评测实现的 precision 不一致")

    rec = extras.localization_records(E, iou_match=0.1)
    res["localization"] = extras.summarize_localization(rec)
    res["hit_curve_thrs"] = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]
    res["hit_curve"] = extras.hit_curve(rec, extras.count_gt(E), res["hit_curve_thrs"])
    res["error_breakdown"] = extras.error_breakdown(gt, dets, score_thr=a.score_thr)
    if ir:
        res["ir_pd"] = extras.ir_pd(gt, dets, score_thr=a.score_thr)
    res["fail"] = fail
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res["metrics"], ensure_ascii=False))
    for f in fail:
        print("FAIL", f)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
