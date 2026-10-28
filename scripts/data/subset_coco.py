"""按目录里的文件名从一个 COCO 标注里取子集（如从 VisDrone trainval 取回官方 val 的 548 张）。

图像 id 与标注 id 保持原值，不重新编号；只做筛选，不改任何框。
用法：
  python scripts/data/subset_coco.py --coco trainval.json --names-from <raw>/VisDrone2019-DET-val/images --out val.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def subset(d, names):
    keep = {im["id"] for im in d["images"] if im["file_name"] in names}
    missing = names - {im["file_name"] for im in d["images"]}
    if missing:
        raise ValueError(f"{len(missing)} 个文件名不在标注里，例如 {sorted(missing)[:3]}")
    return {
        "info": dict(d.get("info", {}), subset_of="trainval", n_images=len(keep)),
        "images": [im for im in d["images"] if im["id"] in keep],
        "annotations": [a for a in d["annotations"] if a["image_id"] in keep],
        "categories": d["categories"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coco", required=True)
    p.add_argument("--names-from", required=True, help="目录；取其中的文件名")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    names = {n for n in os.listdir(a.names_from) if os.path.isfile(os.path.join(a.names_from, n))}
    s = subset(json.load(open(a.coco, encoding="utf-8")), names)
    json.dump(s, open(a.out, "w", encoding="utf-8"))
    print(f"{len(s['images'])} 张图，{len(s['annotations'])} 个标注 → {a.out}")


if __name__ == "__main__":
    sys.exit(main())
