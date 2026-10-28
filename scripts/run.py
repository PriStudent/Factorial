"""实验运行包装器：本项目中【所有】产生结果的命令都必须经它运行。

它负责：
  1. 分配实验 ID，建立 outputs/<实验ID>/
  2. 记录 run_card.json：命令、本项目提交、工作区是否干净、每个第三方仓库的 HEAD 与是否被改动、
     Python 与依赖版本、随机种子、数据锁文件哈希、开始/结束时间、退出码
  3. 把命令中的 {out} 替换为 outputs/<实验ID>/metrics.json，{run_dir} 替换为该目录
  4. 完整日志写入 outputs/<实验ID>/log.txt
  5. 在 experiments/registry.csv 追加一行

规则：工作区有未提交改动时拒绝运行（--allow-dirty 可强制，但会写入 run_card 并在结论中不可作为证据）。

用法：
  python scripts/run.py --phase P1 --hypothesis H2 --seed 0 -- \
      python experiments/pre2_pgbr_oracle.py --synthetic --clutter 25 --out {out}
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd, cwd=ROOT):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def git_state(path, exclude=()):
    """exclude: 不计入“是否干净”的路径（仅本脚本自己写入的 outputs/ 与 registry.csv）。"""
    if sh(["git", "-C", path, "rev-parse", "--git-dir"]) is None:
        return {"commit": None, "dirty": None}
    spec = ["--", "."] + [f":(exclude){e}" for e in exclude] if exclude else []
    return {"commit": sh(["git", "-C", path, "rev-parse", "HEAD"]),
            "dirty": bool(sh(["git", "-C", path, "status", "--porcelain"] + spec))}


def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True)
    p.add_argument("--hypothesis", required=True, help="对应 docs/research/PROTOCOL.md 中的假设编号，如 H2")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--note", default="")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("缺少要运行的命令（写在 -- 之后）")

    proj = git_state(ROOT, exclude=("outputs", "experiments/registry.csv"))
    if proj["dirty"] and not a.allow_dirty:
        sys.exit("工作区有未提交改动：先提交，或加 --allow-dirty（该结果将不能作为证据）")

    third = {}
    tp = os.path.join(ROOT, "third_party")
    for name in sorted(os.listdir(tp)) if os.path.isdir(tp) else []:
        d = os.path.join(tp, name)
        if os.path.isdir(d):
            third[name] = git_state(d)

    now = dt.datetime.now()
    while True:   # 同一秒启动的两个实验（并行运行）会得到同一个 ID：目录已被占用就顺延一秒，不覆盖
        run_id = f"{a.phase}-{a.hypothesis}-{now.strftime('%Y%m%d-%H%M%S')}-s{a.seed}"
        run_dir = os.path.join(ROOT, "outputs", run_id)
        try:
            os.makedirs(run_dir)
            break
        except FileExistsError:
            now += dt.timedelta(seconds=1)
    out = os.path.join(run_dir, "metrics.json")
    cmd = [c.replace("{out}", out).replace("{run_dir}", run_dir) for c in cmd]
    if "--seed" not in cmd and any("experiments/" in c for c in cmd):
        cmd += ["--seed", str(a.seed)]

    card = dict(
        run_id=run_id, phase=a.phase, hypothesis=a.hypothesis, seed=a.seed, note=a.note,
        command=" ".join(shlex.quote(c) for c in cmd),
        project=proj, allow_dirty=a.allow_dirty, third_party=third,
        python=sys.version.split()[0], platform=platform.platform(),
        pip_freeze=(sh([sys.executable, "-m", "pip", "freeze"]) or "").splitlines(),
        data_lock_sha256=sha256(os.path.join(ROOT, "data", "manifest.lock.json")),
        start=dt.datetime.now().isoformat(timespec="seconds"),
    )
    with open(os.path.join(run_dir, "log.txt"), "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    card.update(end=dt.datetime.now().isoformat(timespec="seconds"), exit_code=proc.returncode,
                metrics_sha256=sha256(out))
    with open(os.path.join(run_dir, "run_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, ensure_ascii=False)

    reg = os.path.join(ROOT, "experiments", "registry.csv")
    with open(reg, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([run_id, a.phase, a.hypothesis, a.seed, proj["commit"], proj["dirty"],
                                card["command"], proc.returncode, os.path.relpath(out, ROOT), a.note])
    print(f"{run_id}  退出码={proc.returncode}  结果={os.path.relpath(out, ROOT)}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
