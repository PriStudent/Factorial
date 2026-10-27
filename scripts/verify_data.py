"""数据核对：存在性、统计量、与公开数字的一致性、与锁文件的一致性。

只处理 manifest 中给了 COCO 格式 layout.ann 的数据集；未下载的记为 SKIP（--strict 时为失败）。

用法：
  python scripts/verify_data.py                 # 与 data/manifest.lock.json 比对
  python scripts/verify_data.py --freeze        # 首次下载后生成/更新锁文件（需人工确认后提交）
  python scripts/verify_data.py --strict --only aitodv2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = os.path.join(ROOT, "data", "manifest.lock.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def coco_stats(ann_path, img_dir):
    coco = json.load(open(ann_path, encoding="utf-8"))
    files = {im["file_name"] for im in coco["images"]}
    missing = [f for f in files if not os.path.exists(os.path.join(img_dir, f))] if img_dir else []
    sizes = [(a["bbox"][2] * a["bbox"][3]) ** 0.5 for a in coco["annotations"] if a["bbox"][2] > 0]
    return dict(
        images=len(coco["images"]), annotations=len(coco["annotations"]),
        categories=sorted([c["id"], c["name"]] for c in coco["categories"]),
        mean_object_size_px=round(sum(sizes) / max(len(sizes), 1), 3),
        missing_image_files=len(missing), ann_sha256=sha256(ann_path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--only")
    a = p.parse_args()
    man = yaml.safe_load(open(os.path.join(ROOT, "data", "manifest.yaml"), encoding="utf-8"))
    root = os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, man["root"]))
    lock = json.load(open(LOCK, encoding="utf-8")) if os.path.exists(LOCK) else {}
    fails, warns, new_lock = [], [], dict(lock)

    for name, spec in man["datasets"].items():
        if a.only and name != a.only:
            continue
        anns = (spec.get("layout") or {}).get("ann") or {}
        imgs = (spec.get("layout") or {}).get("images") or {}
        if not anns:
            continue
        derived = (spec.get("layout") or {}).get("derived_ann") or {}   # 如留出集：锁定但不计入总数
        stats = {}
        for split, rel in list(anns.items()) + list(derived.items()):
            path = os.path.join(root, rel)
            if not os.path.exists(path):
                (fails if a.strict else warns).append(f"[{name}/{split}] 未下载：{path}")
                continue
            img_key = split if split in imgs else (derived.get(split) and "trainval")
            st = coco_stats(path, os.path.join(root, imgs[img_key]) if img_key in imgs else None)
            if st["missing_image_files"]:
                fails.append(f"[{name}/{split}] 标注引用的图像缺失 {st['missing_image_files']} 个")
            stats[split] = st
        if not stats:
            continue
        # 与公开数字比对
        exp = spec.get("expected") or {}
        main_stats = {k: v for k, v in stats.items() if k in anns}
        total = sum(s["images"] for s in main_stats.values())
        if "total_images" in exp and len(main_stats) == len(anns) and spec.get("check_total", True):
            e = exp["total_images"]
            if "conflict" in e:
                warns.append(f"[{name}] 公开数字互相矛盾 {[c['value'] for c in e['conflict']]}，实测 {total}，请在 STATUS 中记录")
            elif e["value"] != total:
                fails.append(f"[{name}] 图像总数 {total} ≠ 公开数字 {e['value']}（{e['source']}）")
        # 与锁文件比对
        if name in lock and not a.freeze:
            for split, st in stats.items():
                old = lock[name].get(split)
                if old and old != st:
                    diff = [k for k in st if st[k] != old.get(k)]
                    fails.append(f"[{name}/{split}] 与锁文件不一致：{diff}")
        elif name not in lock and not a.freeze:
            warns.append(f"[{name}] 尚未锁定：确认无误后运行 --freeze")
        new_lock[name] = stats
        print(f"[{name}] " + "；".join(f"{k}: {v['images']} 图 / {v['annotations']} 框 / "
                                       f"{len(v['categories'])} 类 / 平均边长 {v['mean_object_size_px']}px"
                                       for k, v in stats.items()))

    if a.freeze:
        json.dump(new_lock, open(LOCK, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"已写入 {os.path.relpath(LOCK, ROOT)}，请人工核对后提交")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
