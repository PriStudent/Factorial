"""核对 third_party/extraction_manifest.yaml 中每一条提取项是否真实存在。

检查内容（全部在清单锁定的提交上进行，用 `git show <commit>:<file>`，与工作区是否被改动无关）：
  1. 仓库目录存在，且锁定提交可用
  2. 文件存在
  3. 锚点文本存在；若给了行号，锚点必须正好在该行
另外检查：third_party/pins.tsv 与清单中的提交一致；copy_policy 与许可证字段一致。

用法：
  python scripts/verify_manifest.py                      # 只核对已拉取的仓库，未拉取的记为 SKIP
  python scripts/verify_manifest.py --strict             # 未拉取也算失败（阶段 4 前使用）
  python scripts/verify_manifest.py --root /path/to/dir --dirmap '{"Dome-DETR": "RicePasteM_Dome-DETR"}'
退出码：0 全部通过；1 有失败项。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_show(repo_dir: str, commit: str, path: str) -> str | None:
    r = subprocess.run(["git", "-C", repo_dir, "show", f"{commit}:{path}"],
                       capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def has_commit(repo_dir: str, commit: str) -> bool:
    r = subprocess.run(["git", "-C", repo_dir, "cat-file", "-e", f"{commit}^{{commit}}"],
                       capture_output=True)
    return r.returncode == 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=os.path.join(ROOT, "third_party", "extraction_manifest.yaml"))
    p.add_argument("--pins", default=os.path.join(ROOT, "third_party", "pins.tsv"))
    p.add_argument("--root", default=os.path.join(ROOT, "third_party"))
    p.add_argument("--dirmap", default="{}", help="清单名 → 实际目录名 的 JSON 映射")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()

    man = yaml.safe_load(open(a.manifest, encoding="utf-8"))
    dirmap = json.loads(a.dirmap)
    fails, skips, oks = [], [], 0

    # pins.tsv 与清单一致性
    pins = {}
    for line in open(a.pins, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        cols = line.rstrip("\n").split("\t")
        pins[cols[0]] = cols[2]
    for name, spec in man["repos"].items():
        if name in pins and pins[name] != spec["commit"]:
            fails.append(f"[{name}] pins.tsv 提交 {pins[name][:7]} 与清单 {spec['commit'][:7]} 不一致")
        lic, pol = spec.get("license"), spec.get("copy_policy")
        if lic == "none" and pol == "allowed_with_attribution":
            fails.append(f"[{name}] 无许可证却标为可复制")

    for name, spec in man["repos"].items():
        d = os.path.join(a.root, dirmap.get(name, name))
        if not os.path.isdir(d):
            (fails if a.strict else skips).append(f"[{name}] 未拉取：{d}")
            continue
        if not has_commit(d, spec["commit"]):
            fails.append(f"[{name}] 本地没有锁定提交 {spec['commit'][:7]}")
            continue
        for it in spec.get("extract", []):
            text = git_show(d, spec["commit"], it["file"])
            tag = f"[{name}] {it['id']} ({it['file']}"
            if text is None:
                fails.append(f"{tag}) 文件不存在")
                continue
            anchor = it.get("anchor")
            if anchor is None:
                oks += 1
                continue
            lines = text.splitlines()
            hits = [i + 1 for i, l in enumerate(lines) if anchor in l]
            if not hits:
                fails.append(f"{tag}) 找不到锚点：{anchor!r}")
            elif it.get("line") is not None and it["line"] not in hits:
                fails.append(f"{tag}:{it['line']}) 锚点实际在第 {hits} 行")
            else:
                oks += 1

    for s in skips:
        print("SKIP", s)
    for f in fails:
        print("FAIL", f)
    print(f"\n核对通过 {oks} 项，跳过 {len(skips)} 个仓库，失败 {len(fails)} 项")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
