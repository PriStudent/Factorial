"""下载 baselines/registry.yaml 中登记的公开权重到 work/ckpt/，并记录 sha256（work/ckpt/SHA256SUMS.json）。

只下载登记表里、且已由 verify_baselines.py 核对过出处行的链接；不接受命令行传入任意 URL。
  python scripts/baselines/fetch_ckpts.py                  # 全部
  python scripts/baselines/fetch_ckpts.py --only dome_detr
⚠ 状态：本环境未运行（Hugging Face 不在本沙盒网络白名单内）。在 GPU 服务器上运行。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only")
    p.add_argument("--dir", default=os.path.join(ROOT, "work", "ckpt"))
    a = p.parse_args()
    reg = yaml.safe_load(open(os.path.join(ROOT, "baselines", "registry.yaml"), encoding="utf-8"))
    os.makedirs(a.dir, exist_ok=True)
    sums_path = os.path.join(a.dir, "SHA256SUMS.json")
    sums = json.load(open(sums_path)) if os.path.exists(sums_path) else {}
    for name, b in reg["baselines"].items():
        if a.only and name != a.only:
            continue
        for vname, v in (b.get("variants") or {}).items():
            ck = v.get("checkpoint")
            if not ck:
                continue
            fn = os.path.basename(ck["url"])
            dst = os.path.join(a.dir, fn)
            if not os.path.exists(dst):
                print("下载", ck["url"])
                urllib.request.urlretrieve(ck["url"], dst + ".part")
                os.replace(dst + ".part", dst)
            h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
            if fn in sums and sums[fn]["sha256"] != h:
                print(f"FAIL {fn} 的 sha256 与上次记录不同")
                return 1
            sums[fn] = dict(sha256=h, url=ck["url"], baseline=name, variant=vname, source=ck["source"])
            print(f"{name}/{vname}: {fn} sha256={h[:12]}…")
    json.dump(sums, open(sums_path, "w"), indent=2)
    print("记录：", os.path.relpath(sums_path, ROOT), "（把它复制到 docs/gates/ckpt_sha256.json 并提交）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
