"""核对 baselines/registry.yaml：配置文件存在、公开数字与链接确实出现在所注明的行上、数据集与视图名有效。

全部在 pins.tsv 锁定的提交上用 `git show` 读取，不依赖工作区。
  python scripts/verify_baselines.py
  python scripts/verify_baselines.py --root <克隆目录> --dirmap '{"Dome-DETR": "RicePasteM_Dome-DETR"}'
未拉取的仓库记为 SKIP（--strict 时为失败）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_show(repo_dir, commit, path):
    r = subprocess.run(["git", "-C", repo_dir, "show", f"{commit}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def read_pins(path):
    pins = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        c = line.rstrip("\n").split("\t")
        pins[c[0]] = c[2]
    return pins


def check_line(text, src, needle):
    """src 形如 'README.md:50'。返回错误字符串或 None。"""
    f, ln = src.rsplit(":", 1)
    if text is None:
        return f"文件不存在：{f}"
    lines = text.splitlines()
    n = int(ln)
    if n < 1 or n > len(lines):
        return f"{src} 超出文件行数 {len(lines)}"
    if needle not in lines[n - 1]:
        return f"{src} 上找不到 “{needle}”（该行：{lines[n - 1][:120]}）"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--registry", default=os.path.join(ROOT, "baselines", "registry.yaml"))
    p.add_argument("--root", default=os.path.join(ROOT, "third_party"))
    p.add_argument("--dirmap", default="{}")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    reg = yaml.safe_load(open(a.registry, encoding="utf-8"))
    pins = read_pins(os.path.join(ROOT, "third_party", "pins.tsv"))
    datasets = set(yaml.safe_load(open(os.path.join(ROOT, "data", "manifest.yaml"), encoding="utf-8"))["datasets"])
    views = set(yaml.safe_load(open(os.path.join(ROOT, "data", "views.yaml"), encoding="utf-8"))["views"])
    dirmap = json.loads(a.dirmap)
    fails, skips, oks = [], [], 0
    cache = {}

    def show(repo, path):
        key = (repo, path)
        if key not in cache:
            d = os.path.join(a.root, dirmap.get(repo, repo))
            cache[key] = git_show(d, pins[repo], path)
        return cache[key]

    for name, b in reg["baselines"].items():
        repo = b["repo"]
        for k in ("tier", "status"):
            if k not in b:
                fails.append(f"[{name}] 缺字段 {k}")
        if repo not in pins:
            fails.append(f"[{name}] 仓库 {repo} 不在 pins.tsv")
            continue
        rdir = os.path.join(a.root, dirmap.get(repo, repo))
        present = os.path.isdir(rdir) and subprocess.run(
            ["git", "-C", rdir, "cat-file", "-e", pins[repo] + "^{commit}"], capture_output=True).returncode == 0
        for vname, v in (b.get("variants") or {}).items():
            tag = f"[{name}/{vname}]"
            if v.get("dataset") not in datasets:
                fails.append(f"{tag} 数据集 {v.get('dataset')} 不在 data/manifest.yaml")
            if v.get("view") and v["view"] not in views:
                fails.append(f"{tag} 视图 {v['view']} 不在 data/views.yaml")
            if not present:
                (fails if a.strict else skips).append(f"{tag} 仓库 {repo} 未拉取到锁定提交")
                continue
            if not v.get("config_is_api"):
                if show(repo, v["config"]) is None:
                    fails.append(f"{tag} 配置不存在：{repo}@{pins[repo][:7]}:{v['config']}")
                else:
                    oks += 1
            items = [(r.get("source_repo", repo), r["source"], r["value"]) for r in v.get("reported", [])]
            if v.get("checkpoint"):
                items.append((repo, v["checkpoint"]["source"], v["checkpoint"]["url"]))
            for srepo, src, needle in items:
                if srepo not in pins:
                    fails.append(f"{tag} 来源仓库 {srepo} 不在 pins.tsv")
                    continue
                err = check_line(show(srepo, src.rsplit(":", 1)[0]), src, str(needle))
                if err:
                    fails.append(f"{tag} {srepo}:{err}")
                else:
                    oks += 1
    for s in skips:
        print("SKIP", s)
    for f in fails:
        print("FAIL", f)
    print(f"通过 {oks} 项，失败 {len(fails)} 项，跳过 {len(skips)} 项")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
