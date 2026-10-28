"""下载 Dome-DETR / BUTR 的 HGNetV2 预训练骨干到 weight/hgnetv2/，并记录 sha256（docs/gates/backbone_sha256.json）。

为什么要有这一步：Dome-DETR 的 hgnetv2.py 在本地缺文件时才下载，而下载分支里调用 torch.distributed.barrier()；
本项目在 Windows 单卡上不初始化进程组（见 make_cmd.py），所以那条分支会抛错，随后被它自己的 `exit()` 吞掉（退出码 0）。
把文件事先下好，训练就不会走到那条分支。

只接受锁定提交里 hgnetv2.py 登记的 URL，不接受命令行传入任意 URL。
  python scripts/baselines/fetch_backbones.py                  # B0（Dome-S）、B2（Dome-M）、B4（Dome-L）
  python scripts/baselines/fetch_backbones.py --reverify       # 对已有文件另下一份比较 sha256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "third_party", "Dome-DETR", "src", "nn", "backbone", "hgnetv2.py")
NEEDED = ("B0", "B2", "B4")          # configs/dome 里 S / M / L 用的骨干
RECORD = os.path.join(ROOT, "docs", "gates", "backbone_sha256.json")


def urls():
    text = open(SRC, encoding="utf-8").read()
    found = {n: u for u, n in re.findall(r'"url":\s*"(https://[^"]*/PPHGNetV2_(B\d)_stage1\.pth)"', text)}
    missing = [n for n in NEEDED if n not in found]
    if missing:
        raise SystemExit(f"{SRC} 里找不到 {missing} 的 URL")
    return {n: found[n] for n in NEEDED}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst):
    urllib.request.urlretrieve(url, dst + ".part")
    os.replace(dst + ".part", dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=os.path.join(ROOT, "weight", "hgnetv2"))
    p.add_argument("--reverify", action="store_true", help="对已有文件另下一份，比较 sha256")
    a = p.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    rec = json.load(open(RECORD, encoding="utf-8")) if os.path.exists(RECORD) else {}
    for name, url in urls().items():
        fn = f"PPHGNetV2_{name}_stage1.pth"
        dst = os.path.join(a.dir, fn)
        if not os.path.exists(dst):
            print("下载", url)
            download(url, dst)
        h = sha256(dst)
        if a.reverify:
            with tempfile.TemporaryDirectory() as tmp:
                other = os.path.join(tmp, fn)
                download(url, other)
                if sha256(other) != h:
                    print(f"FAIL {fn}：重新下载的文件与本地文件的 sha256 不同")
                    return 1
            print(f"{fn}：重新下载的文件与本地一致")
        if fn in rec and rec[fn]["sha256"] != h:
            print(f"FAIL {fn} 的 sha256 与上次记录不同")
            return 1
        rec[fn] = dict(sha256=h, url=url, size=os.path.getsize(dst), source="third_party/Dome-DETR/src/nn/backbone/hgnetv2.py")
        print(f"{fn} sha256={h[:12]}… {os.path.getsize(dst)} 字节")
    os.makedirs(os.path.dirname(RECORD), exist_ok=True)
    json.dump(rec, open(RECORD, "w", encoding="utf-8"), indent=2)
    print("记录：", os.path.relpath(RECORD, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
