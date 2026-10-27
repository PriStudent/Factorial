"""VisDrone2019-DET 官方 txt 标注 → COCO JSON。

txt 每行：x,y,w,h,score,category,truncation,occlusion；类别 0 = 忽略区域，11 = others，1–10 为目标类。

三种协议（研究决定 D-VIS-1，见 docs/data/DATA_PROTOCOL.md）：
  dome   复现 Dome-DETR@2dde3bc:tools/dataset/visdrone2coco.py：丢弃类别 11；类别 0 保留为
         category_id=0、iscrowd=1、ignore=1（类别 0 不在 categories 中）
  butr   复现 BUTR@e90f918:tools/dataset/visdrone2coco.py：丢弃类别 0 与 11
  clean  与 butr 的标注内容相同（无忽略区域），用于复现 BUTR 与不支持 iscrowd 的基线
本项目统一评测用 dome 标注 + 忽略区域过滤（D-VIS-1，与 Dome-DETR 的 VisdroneCocoEvaluator 一致）
与两个原脚本的差异（有意为之）：图像按文件名排序后从 1 编号（原脚本按 os.listdir 的顺序，
在不同机器上可能不同）；输出文件名由 --out 指定。标注内容与原脚本逐条一致（tests/test_data.py 用原脚本比对）。

用法：
  python scripts/data/visdrone_to_coco.py --split-dir data/raw/visdrone/VisDrone2019-DET-train \
      --protocol clean --out data/coco/visdrone/annotations/train.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from PIL import Image

CATEGORIES = [{"id": i, "name": n, "supercategory": "nark"} for i, n in enumerate(
    ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"],
    start=1)]


def parse_line(line: str):
    """与原脚本相同的解析：去掉换行与行尾逗号后按逗号切分为整数。"""
    line = line.replace("\n", "")
    if line.endswith(","):
        line = line.rstrip(",")
    return [int(v) for v in line.split(",")]


def convert(split_dir: str, protocol: str):
    ann_dir = os.path.join(split_dir, "annotations")
    img_dir = os.path.join(split_dir, "images")
    names = sorted(f for f in os.listdir(ann_dir) if f.endswith(".txt"))
    images, anns = [], []
    aid = 1
    for iid, fname in enumerate(names, start=1):
        stem = fname[:-4]
        w, h = Image.open(os.path.join(img_dir, stem + ".jpg")).size
        images.append({"id": iid, "file_name": stem + ".jpg", "width": w, "height": h})
        with open(os.path.join(ann_dir, fname), encoding="utf-8") as f:
            for line in f.readlines():
                if not line.strip():
                    continue
                v = parse_line(line)
                cat = v[5]
                if cat == 11:
                    continue
                if cat == 0 and protocol in ("butr", "clean"):
                    continue
                a = {"id": aid, "image_id": iid, "bbox": v[:4], "category_id": cat,
                     "iscrowd": int(cat == 0), "segmentation": [], "area": v[2] * v[3]}
                if protocol == "dome":
                    a["ignore"] = int(cat == 0)
                anns.append(a)
                aid += 1
    return {"info": {"protocol": protocol, "source": os.path.basename(split_dir.rstrip("/"))},
            "images": images, "annotations": anns, "categories": CATEGORIES}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split-dir", required=True, help="含 annotations/ 与 images/ 的官方划分目录")
    p.add_argument("--protocol", choices=["dome", "butr", "clean"], required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    coco = convert(a.split_dir, a.protocol)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(coco, f)
    print(f"{len(coco['images'])} 张图，{len(coco['annotations'])} 个标注（协议 {a.protocol}）→ {a.out}")


if __name__ == "__main__":
    sys.exit(main())
