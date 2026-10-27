"""按 data/views.yaml 为各基线建立数据“视图”（符号链接），规范数据只存一份。

  python scripts/data/make_views.py                      # 建立全部视图
  python scripts/data/make_views.py --only mmdet_aitod   # 只建一个
  python scripts/data/make_views.py --check              # 只核对已有视图的链接是否都指向存在的目标
链接为相对路径，整个 data/ 目录移动后仍然有效。src 不存在时报错，不建立悬空链接。
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def link(src_abs, dst_abs):
    os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
    if os.path.lexists(dst_abs):
        if os.path.islink(dst_abs) and os.path.realpath(dst_abs) == os.path.realpath(src_abs):
            return False
        raise FileExistsError(f"已存在且不是指向 {src_abs} 的链接：{dst_abs}")
    os.symlink(os.path.relpath(src_abs, os.path.dirname(dst_abs)), dst_abs)
    return True


def build(data_dir, spec, only=None, check=False, skips=None):
    errors, made = [], 0
    for name, v in spec["views"].items():
        if only and name != only:
            continue
        for ln in v["links"]:
            src = os.path.join(data_dir, ln["src"])
            dst = os.path.join(data_dir, v["root"], ln["dst"])
            if not os.path.exists(src):
                if skips is not None:          # --present-only：数据未准备好的视图记为 SKIP
                    skips.append(f"[{name}] 源不存在（数据未准备）：{ln['src']}")
                else:
                    errors.append(f"[{name}] 源不存在：{ln['src']}")
                continue
            if check:
                if ln["type"] != "dir_files":
                    targets = [dst]
                else:   # 源目录中的每个文件都要有链接；视图目录中的每个链接都不能悬空
                    targets = {os.path.join(dst, f) for f in os.listdir(src)}
                    if os.path.isdir(dst):
                        targets |= {os.path.join(dst, f) for f in os.listdir(dst)
                                    if os.path.islink(os.path.join(dst, f))}
                for t in sorted(targets):
                    if not os.path.exists(t):
                        errors.append(f"[{name}] 缺少或悬空：{os.path.relpath(t, data_dir)}")
                    elif os.path.islink(t) and ln["type"] == "file" and \
                            os.path.realpath(t) != os.path.realpath(src):
                        errors.append(f"[{name}] 链接指向错误：{os.path.relpath(t, data_dir)}")
                continue
            try:
                if ln["type"] in ("file", "dir"):
                    made += link(src, dst)
                elif ln["type"] == "dir_files":
                    for f in sorted(os.listdir(src)):
                        made += link(os.path.join(src, f), os.path.join(dst, f))
                else:
                    errors.append(f"[{name}] 未知类型 {ln['type']}")
            except FileExistsError as e:
                errors.append(f"[{name}] {e}")
    return made, errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data")))
    p.add_argument("--spec", default=os.path.join(ROOT, "data", "views.yaml"))
    p.add_argument("--only")
    p.add_argument("--check", action="store_true")
    p.add_argument("--present-only", action="store_true", help="只核对数据已准备好的视图，其余记 SKIP（verify_all 使用）")
    a = p.parse_args()
    skips = [] if a.present_only else None
    made, errors = build(a.data_dir, yaml.safe_load(open(a.spec, encoding="utf-8")), a.only, a.check, skips)
    for s in skips or []:
        print("SKIP", s)
    for e in errors:
        print("FAIL", e)
    print(("核对完成" if a.check else f"新建链接 {made} 个") + f"，错误 {len(errors)} 项")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
