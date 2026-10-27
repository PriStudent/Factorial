"""把多个图像目录中的文件以相对符号链接汇总到一个目录（如 VisDrone train + val → images/trainval）。

文件名冲突时报错，不覆盖；重复运行不重建已正确的链接。
  python scripts/data/link_images.py --srcs data/raw/visdrone/VisDrone2019-DET-train/images \
      data/raw/visdrone/VisDrone2019-DET-val/images --dst data/coco/visdrone/images/trainval
"""
from __future__ import annotations

import argparse
import os
import sys


def link_all(srcs, dst):
    os.makedirs(dst, exist_ok=True)
    made, seen = 0, {}
    for s in srcs:
        for f in sorted(os.listdir(s)):
            if f in seen:
                raise FileExistsError(f"文件名冲突：{f} 同时出现在 {seen[f]} 与 {s}")
            seen[f] = s
            src, d = os.path.join(s, f), os.path.join(dst, f)
            if os.path.lexists(d):
                if os.path.realpath(d) == os.path.realpath(src):
                    continue
                raise FileExistsError(f"已存在且指向别处：{d}")
            os.symlink(os.path.relpath(src, dst), d)
            made += 1
    return made, len(seen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--srcs", nargs="+", required=True)
    p.add_argument("--dst", required=True)
    a = p.parse_args()
    made, total = link_all(a.srcs, a.dst)
    print(f"{total} 个文件，新建链接 {made} 个 → {a.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
