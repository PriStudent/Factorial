"""合并多个 COCO 标注（如 VisDrone train + val → trainval）。

图像与标注重新从 1 编号；要求各输入的 categories 完全相同；file_name 必须唯一（加 --prefix 可为每个输入加目录前缀）。
用法：
  python scripts/data/merge_coco.py --inputs train.json val.json --prefixes train/ val/ --out trainval.json
"""
from __future__ import annotations

import argparse
import json
import sys


def merge(inputs, prefixes):
    cats, images, anns = None, [], []
    seen = set()
    for path, pre in zip(inputs, prefixes):
        d = json.load(open(path, encoding="utf-8"))
        if cats is None:
            cats = d["categories"]
        elif d["categories"] != cats:
            raise ValueError(f"{path} 的 categories 与第一个输入不同")
        idmap = {}
        for im in d["images"]:
            fn = pre + im["file_name"]
            if fn in seen:
                raise ValueError(f"file_name 重复：{fn}（用 --prefixes 区分）")
            seen.add(fn)
            new = dict(im, id=len(images) + 1, file_name=fn)
            idmap[im["id"]] = new["id"]
            images.append(new)
        for a in d["annotations"]:
            anns.append(dict(a, id=len(anns) + 1, image_id=idmap[a["image_id"]]))
    return {"info": {"merged_from": list(inputs)}, "images": images, "annotations": anns, "categories": cats}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--prefixes", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    prefixes = a.prefixes or [""] * len(a.inputs)
    if len(prefixes) != len(a.inputs):
        sys.exit("--prefixes 数量须与 --inputs 相同")
    m = merge(a.inputs, prefixes)
    json.dump(m, open(a.out, "w", encoding="utf-8"))
    print(f"{len(m['images'])} 张图，{len(m['annotations'])} 个标注 → {a.out}")


if __name__ == "__main__":
    sys.exit(main())
