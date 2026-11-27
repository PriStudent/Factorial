"""Dome-DETR 评测器的“导出预测”版本：评测结果与原版完全相同，另外把全部原始预测写成 COCO 结果 JSON，
供本项目统一评测器 eval/evaluate.py 使用（定位附加指标、配对自助法都需要逐框预测）。

⚠ 状态：本环境无法安装 PyTorch，此文件【未运行过】。P0 第一项任务就是运行并核对（docs/phases/P0_baseline.md）。

改动来源（manifest id 见 third_party/extraction_manifest.yaml）：
  - dome.eval.aitod_evaluator      src/data/dataset/coco_eval_aitod.py:24       AitodCocoEvaluator
  - dome.eval.visdrone_evaluator   src/data/dataset/coco_eval_visdrone.py:133   VisdroneCocoEvaluator
  - dome.eval.convert_to_xywh      src/data/dataset/coco_eval_aitod.py:187
  - dome.core.register             src/core/workspace.py:15（force=True 允许覆盖同名组件，F23）
  - dome.core.create_getattr       src/core/workspace.py:119（按类型名在 _pymodule 中取类，F22）
  - dome.yaml.evaluator_whitelist  src/core/yaml_config.py:126（类型名必须在白名单内，F22）
  - dome.dist.all_gather           src/misc/dist_utils.py:216

为什么用同名覆盖：Dome-DETR 只接受白名单中的评测器名字（F22），新名字会直接报错；因此本模块以
`AitodCocoEvaluator` / `VisdroneCocoEvaluator` 之名、force=True 重新注册子类，并在本模块中以同名属性暴露
（create 用 getattr(_pymodule, 类型名) 取类）。只有经 scripts/train_dome_geophys.py 启动、导入了
geophys.adapters.dome_detr 时才生效；直接运行 Dome-DETR 的 train.py 不受影响。

与原实现的差异：
  1. update() 先把本批预测（原图像素，xyxy → xywh，未经任何过滤）追加到 self._geophys_rows，再调用原 update()
  2. synchronize_between_processes() 先调用原实现，再 all_gather 全部进程的预测，主进程写文件
  3. 只有设置环境变量 GEOPHYS_PRED_OUT=<路径.json> 时才导出；未设置时行为与原版逐字相同
  4. 导出的是 VisDrone 忽略区域过滤**之前**的预测；过滤由 eval/evaluate.py 按同一规则执行（D-VIS-1）
  5. （H14，2026-11-27）若后处理结果带 lat_base / lat_mass（lattice_export，GEOPHYS_LATTICE_EXPORT=1），边长 < 16 px 的行多两个字段；其余字段不变
P0 核对：同一权重下，Dome-DETR 打印的 AP 与 eval/evaluate.py 对导出文件算出的 AP 必须一致（DATA_PROTOCOL 第 6 节）。
"""
from __future__ import annotations

import json
import os

from src.core import register
from src.data.dataset.coco_eval_aitod import AitodCocoEvaluator as _AitodBase
from src.data.dataset.coco_eval_aitod import convert_to_xywh
from src.data.dataset.coco_eval_visdrone import VisdroneCocoEvaluator as _VisBase
from src.misc import dist_utils

ENV = "GEOPHYS_PRED_OUT"


class _ExportMixin:
    def _rows(self, predictions):
        rows = []
        for image_id, p in predictions.items():
            if len(p) == 0 or len(p["boxes"]) == 0:
                continue
            boxes = convert_to_xywh(p["boxes"]).tolist()
            scores, labels = p["scores"].tolist(), p["labels"].tolist()
            new = [{"image_id": int(image_id), "category_id": int(labels[k]),
                    "bbox": [float(v) for v in b], "score": float(scores[k])}
                   for k, b in enumerate(boxes)]
            if "lat_base" in p:   # H14 lattice_export (GEOPHYS_LATTICE_EXPORT=1): only for boxes with sqrt(w*h) < 16 px
                base, mass = p["lat_base"].tolist(), p["lat_mass"].tolist()
                for k, r in enumerate(new):
                    w, h = r["bbox"][2], r["bbox"][3]
                    if w > 0 and h > 0 and (w * h) ** 0.5 < 16:
                        r["lat_base"] = [int(v) for v in base[k]]
                        r["lat_mass"] = [[round(float(v), 5) for v in row] for row in mass[k]]
            rows.extend(new)
        return rows

    def cleanup(self):
        super().cleanup()
        self._geophys_rows = []

    def update(self, predictions):
        if os.environ.get(ENV):
            if not hasattr(self, "_geophys_rows"):
                self._geophys_rows = []
            self._geophys_rows.extend(self._rows(predictions))
        super().update(predictions)

    def synchronize_between_processes(self):
        super().synchronize_between_processes()
        out = os.environ.get(ENV)
        if not out:
            return
        parts = dist_utils.all_gather(getattr(self, "_geophys_rows", []))
        if dist_utils.is_main_process():
            rows = [r for part in parts for r in part]
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(rows, f)
            print(f"[geophys] 已导出 {len(rows)} 个预测 → {out}")


class ExportingAitodCocoEvaluator(_ExportMixin, _AitodBase):
    pass


class ExportingVisdroneCocoEvaluator(_ExportMixin, _VisBase):
    pass


# create() 以类型名在本模块中取类（F22），因此同名属性必须指向子类
AitodCocoEvaluator = ExportingAitodCocoEvaluator
VisdroneCocoEvaluator = ExportingVisdroneCocoEvaluator
register(name="AitodCocoEvaluator", force=True)(ExportingAitodCocoEvaluator)
register(name="VisdroneCocoEvaluator", force=True)(ExportingVisdroneCocoEvaluator)
