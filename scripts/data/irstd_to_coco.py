"""红外小目标数据集（掩膜标注）→ COCO 框标注。

研究决定（记录于 docs/data/DATA_PROTOCOL.md）：
  D-IR-1 目标 = 掩膜的 8 连通域，与 BasicIRSTD 的 PD_FA 一致（measure.label(connectivity=2)，
         BasicIRSTD@95650c3:metrics.py:47）。这里用 scipy.ndimage.label + 3×3 全 1 结构元，二者定义相同。
  D-IR-2 框 = 连通域的外接矩形，按像素边界取：x = 最小列，w = 最大列 - 最小列 + 1（像素 (i,j) 覆盖 [j,j+1)）。
         area 取框面积 w·h，使尺寸分档与航拍数据集一致；连通域像素数另存为 mask_area。
  D-IR-3 掩膜二值化阈值默认 127（官方掩膜取值为 {0,255}；出现其他取值时报警）。
  D-IR-4 掩膜与图像尺寸不一致时默认报错；加 --resize-mismatched 才用最近邻缩放到图像尺寸，
         并把受影响的图像名写入输出 JSON 的 info.resized_masks。已知 SIRST 原始发布中 Misc_111 不一致（1/427）。

用法（BasicIRSTD 布局：images/、masks/、img_idx/train_<名>.txt）：
  python scripts/data/irstd_to_coco.py --root data/raw/irstd/IRSTD-1K --split-file img_idx/train_IRSTD-1K.txt \
      --out data/coco/irstd1k/annotations/train.json
SIRST 原始布局（掩膜名带 _pixels0 后缀）：
  python scripts/data/irstd_to_coco.py --root data/raw/sirst --images images --masks masks --mask-suffix _pixels0 \
      --split-file idx_427/train.txt --out data/coco/sirst/annotations/train.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

STRUCT8 = np.ones((3, 3), dtype=int)


def mask_to_boxes(mask: np.ndarray, thresh: int = 127):
    """返回 [(x, y, w, h, 像素数, (质心列, 质心行))]，按 (y, x) 排序以保证确定性。
    质心为连通域像素索引坐标的均值，与 skimage regionprops 的 centroid 定义相同（BasicIRSTD 的 Pd 用它）。"""
    lab, n = ndi.label(mask > thresh, structure=STRUCT8)
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        ys, xs = sl
        rr, cc = np.nonzero(lab[sl] == k)
        npx = int(rr.size)
        cen = (float(cc.mean() + xs.start), float(rr.mean() + ys.start))
        out.append((xs.start, ys.start, xs.stop - xs.start, ys.stop - ys.start, npx, cen))
    return sorted(out, key=lambda b: (b[1], b[0]))


def read_split(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def convert(root, images, masks, split_file, mask_suffix, img_ext, thresh, name, resize_mismatched=False):
    names = read_split(os.path.join(root, split_file))
    imgs, anns, warns, resized = [], [], [], []
    aid = 1
    for iid, stem in enumerate(sorted(names), start=1):
        ip = os.path.join(root, images, stem + img_ext)
        mp = os.path.join(root, masks, stem + mask_suffix + ".png")
        if not os.path.exists(ip) or not os.path.exists(mp):
            raise FileNotFoundError(f"缺少图像或掩膜：{ip} / {mp}")
        w, h = Image.open(ip).size
        m = np.array(Image.open(mp).convert("L"))
        if m.shape != (h, w):
            if not resize_mismatched:
                raise ValueError(f"{stem}: 掩膜尺寸 {m.shape[::-1]} 与图像 {(w, h)} 不一致（可加 --resize-mismatched）")
            m = np.array(Image.fromarray(m).resize((w, h), Image.NEAREST))
            resized.append(stem)
            warns.append(f"{stem}: 掩膜已按最近邻缩放到图像尺寸")
        vals = set(np.unique(m).tolist())
        if not vals <= {0, 255}:
            warns.append(f"{stem}: 掩膜取值不是 {{0,255}}：{sorted(vals)[:6]}")
        imgs.append({"id": iid, "file_name": stem + img_ext, "width": w, "height": h})
        for x, y, bw, bh, npx, cen in mask_to_boxes(m, thresh):
            anns.append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [x, y, bw, bh],
                         "area": bw * bh, "mask_area": npx, "centroid": [round(cen[0], 4), round(cen[1], 4)],
                         "iscrowd": 0})
            aid += 1
    coco = {"info": {"description": f"{name} 由掩膜按 8 连通域转换（D-IR-1~4）", "source_split": split_file,
                     "resized_masks": resized},
            "images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "target"}]}
    return coco, warns


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--images", default="images")
    p.add_argument("--masks", default="masks")
    p.add_argument("--split-file", required=True)
    p.add_argument("--mask-suffix", default="")
    p.add_argument("--img-ext", default=".png")
    p.add_argument("--thresh", type=int, default=127)
    p.add_argument("--name", default="irstd")
    p.add_argument("--resize-mismatched", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    coco, warns = convert(a.root, a.images, a.masks, a.split_file, a.mask_suffix, a.img_ext, a.thresh, a.name,
                          a.resize_mismatched)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False)
    for w in warns[:20]:
        print("WARN", w)
    print(f"{len(coco['images'])} 张图，{len(coco['annotations'])} 个目标 → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
