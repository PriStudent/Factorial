"""核对已拉取的第三方仓库：HEAD 等于 pins.tsv 中的锁定提交，且工作区没有任何改动。

第三方代码只读。任何改动（包括用 Bash/sed 绕过编辑权限的改动）都会在这里被发现。
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    fails, n = [], 0
    for line in open(os.path.join(ROOT, "third_party", "pins.tsv"), encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        name, repo, commit = line.split("\t")[:3]
        d = os.path.join(ROOT, "third_party", name)
        if not os.path.isdir(d):
            continue
        n += 1
        head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        if head != commit:
            fails.append(f"[{name}] HEAD {head[:7]} ≠ 锁定提交 {commit[:7]}")
        if dirty:
            fails.append(f"[{name}] 第三方代码被改动：\n{dirty}")
    for f in fails:
        print("FAIL", f)
    print(f"已检查 {n} 个第三方仓库，失败 {len(fails)} 项")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
