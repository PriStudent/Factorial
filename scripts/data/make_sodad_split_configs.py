"""为 CFINet 的 SODA-D 切图工具生成 train/val/test 三份配置。

依据（CFINet@45af342，均已读原文）：
- 仓库只有 tools/img_split/split_configs/split_train.json；README 提到的 split_val/test.json 不存在（source_audit F11）
- sodad_split.py:79  标注读取 osp.join(oriAnnDir, mode + '.json')
- sodad_split.py:64-65,80  输出到 splDir/Images/<mode>/ 与 splDir/Annotations/<mode>.json → 三个划分共用同一个 splDir
- sodad_split.py:348  图像读取 osp.join(oriImgDir, fileName)
- sodad_split.py:528-537  cfgJson 中的键覆盖命令行默认值
本脚本只替换 mode、oriImgDir、oriAnnDir、splDir，其余参数（patch 800、步长 150、interAreaIgnThr 0.40 等）保持模板原值。

SODA-D 原始图像是否按划分分子目录，未在已读来源中确认（STATUS 未决问题 Q-DATA-1）：
下载后先查看，若为 Images/<划分>/ 则加 --img-subdir-per-split，否则所有划分共用 Images/。

  python scripts/data/make_sodad_split_configs.py --raw data/raw/sodad --out-dir data/work/sodad_split [--img-subdir-per-split]
然后在 env-mmdet2 中对每个划分运行：
  python third_party/CFINet/tools/img_split/sodad_split.py --cfgJson data/work/sodad_split/configs/split_<划分>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLATE = os.path.join(ROOT, "third_party", "CFINet", "tools", "img_split", "split_configs", "split_train.json")
KEYS = ("mode", "oriImgDir", "oriAnnDir", "splDir")


def _abs(p: str) -> str:
    """绝对路径，输出统一用正斜杠（Windows 的 Python 也接受）；以 / 开头的路径不强加盘符。"""
    p = os.path.normpath(p)
    if not (p.startswith(("/", "\\")) or os.path.isabs(p)):
        p = os.path.abspath(p)
    return p.replace("\\", "/")


def make(template: dict, raw: str, out_dir: str, split: str, per_split: bool) -> dict:
    missing = [k for k in KEYS if k not in template]
    if missing:
        raise KeyError(f"模板缺少字段 {missing}，CFINet 版本可能已变化，先核对 extraction_manifest")
    cfg = dict(template)
    cfg["mode"] = split
    img = os.path.join(raw, "Images", split) if per_split else os.path.join(raw, "Images")
    cfg["oriImgDir"] = _abs(img)
    cfg["oriAnnDir"] = _abs(os.path.join(raw, "Annotations"))
    cfg["splDir"] = _abs(os.path.join(out_dir, "split"))
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--template", default=TEMPLATE)
    p.add_argument("--raw", required=True, help="SODA-D 原始数据目录（含 Images/ 与 Annotations/<划分>.json）")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--img-subdir-per-split", action="store_true")
    a = p.parse_args()
    tpl = json.load(open(a.template, encoding="utf-8"))
    os.makedirs(os.path.join(a.out_dir, "configs"), exist_ok=True)
    for split in ("train", "val", "test"):
        ann = os.path.join(a.raw, "Annotations", f"{split}.json")
        if not os.path.exists(ann):
            print("WARN 标注不存在（未下载或布局不同）：", ann)
        path = os.path.join(a.out_dir, "configs", f"split_{split}.json")
        json.dump(make(tpl, a.raw, a.out_dir, split, a.img_subdir_per_split),
                  open(path, "w", encoding="utf-8"), indent=2)
        print("写入", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
