"""Dome-DETR 适配：在匈牙利匹配代价中加入 NWD 项（提案方法 E 节第 3 条）。

状态：forward 已由 tests/test_adapters.py 在 CPU 上运行（NWD 权重为 0 时与原 HungarianMatcher 给出相同分配；NWD 项能改变分配）。未做过用该匹配器的训练。

改动来源：third_party/Dome-DETR/src/zoo/dome/matcher.py（提交 2dde3bc，Apache-2.0，
原文件标注 “Copied from D-FINE”）。原实现的代价为
    C = cost_bbox·L1 + cost_class·focal + cost_giou·(-GIoU)
这里增加 cost_nwd·(1 - NWD)。NWD 需要原图像素坐标，因此用 targets[i]["orig_size"]（[w, h]，
见 Dome-DETR 的 src/data/dataset/coco_dataset.py 第 187 行）把归一化 cxcywh 换算成像素 xyxy。

与原实现的另一处差异：原实现先算整批 (bs·nq)×(全部 GT) 的代价矩阵，再按图切块只用对角块；
这里直接逐图计算对角块，结果相同，但避免 AI-TOD 这类单图目标很多时的大矩阵显存开销。

使用：先 import geophys.adapters.dome_detr 完成注册，配置里写
    matcher: {type: NWDHungarianMatcher, weight_dict: {cost_class: 2, cost_bbox: 5, cost_giou: 2, cost_nwd: 2}}
cost_nwd 的取值需要在验证集上调，2 只是起点。
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.core import register                                   # Dome-DETR 的注册器
from src.zoo.dome.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from src.zoo.dome.matcher import HungarianMatcher

from geophys.torch_ops.nwd import pairwise_nwd


@register()
class NWDHungarianMatcher(HungarianMatcher):
    def __init__(self, weight_dict, use_focal_loss=False, alpha=0.25, gamma=2.0):
        super().__init__(weight_dict, use_focal_loss=use_focal_loss, alpha=alpha, gamma=gamma)
        self.cost_nwd = weight_dict.get("cost_nwd", 0.0)

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets, return_topk=False):
        if return_topk:
            # one-to-many 分支保持原实现，避免改动 Dome-DETR 的训练配方
            return super().forward(outputs, targets, return_topk=return_topk)

        logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]
        indices = []
        for b, t in enumerate(targets):
            if len(t["boxes"]) == 0:
                empty = torch.as_tensor([], dtype=torch.int64)
                indices.append((empty, empty))
                continue
            prob = F.sigmoid(logits[b]) if self.use_focal_loss else logits[b].softmax(-1)
            prob = prob[:, t["labels"]]
            if self.use_focal_loss:
                neg = (1 - self.alpha) * prob ** self.gamma * (-(1 - prob + 1e-8).log())
                pos = self.alpha * (1 - prob) ** self.gamma * (-(prob + 1e-8).log())
                cost_class = pos - neg
            else:
                cost_class = -prob
            cost_bbox = torch.cdist(boxes[b], t["boxes"], p=1)
            pb, tb = box_cxcywh_to_xyxy(boxes[b]), box_cxcywh_to_xyxy(t["boxes"])
            cost_giou = -generalized_box_iou(pb, tb)
            C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
            if self.cost_nwd:
                wh = t["orig_size"].to(pb.dtype).repeat(2)          # [w, h, w, h]
                C = C + self.cost_nwd * (1 - pairwise_nwd(pb * wh, tb * wh))
            C = torch.nan_to_num(C, nan=1.0).cpu()
            i, j = linear_sum_assignment(C)
            indices.append((torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)))
        return {"indices": indices}
