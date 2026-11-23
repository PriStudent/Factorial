"""H12 ctrl 选模：在 {起点, 每个额外 epoch} 中按 holdout AP_vt 点估计选一个（设计第 4 节；并列取额外轮数较少者）。

  python -m experiments.h12.select_ctrl --cand 11=outputs/<起点 holdout 评测>/metrics.json \
      --cand 12=outputs/<epoch12 评测>/metrics.json --cand 13=... --start 11 --ckpt-dir outputs/<续训>/ckpt \
      --start-ckpt outputs/<检测器>/ckpt/best_stg2.pth --seed 0 --out {out}

输出 metrics.json：每个候选的 AP_verytiny 与来源文件 sha256、选中的 epoch 与对应检查点（起点 = 原检查点，ctrl 的 test 预测即 orig）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

KEY = "AP_verytiny"


def select(values):
    """values: {epoch: AP_vt}。最大值；并列时取 epoch 最小者（额外训练最少）。"""
    best = max(values.values())
    return min(e for e, v in values.items() if v == best)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cand", action="append", required=True, metavar="EPOCH=METRICS_JSON")
    p.add_argument("--start", type=int, required=True, help="续训起点 epoch（= 原检查点的 last_epoch）")
    p.add_argument("--start-ckpt", required=True)
    p.add_argument("--ckpt-dir", required=True, help="续训的 ckpt 目录（epoch<编号>.pth）")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    values, src = {}, {}
    for c in a.cand:
        e, path = c.split("=", 1)
        e = int(e)
        m = json.load(open(path, encoding="utf-8"))
        values[e] = float(m["metrics"][KEY])
        src[e] = {"metrics": path, "sha256": sha256(path), "pred": m.get("pred")}
    if a.start not in values:
        raise SystemExit("候选必须包含起点")
    chosen = select(values)
    ckpt = a.start_ckpt if chosen == a.start else os.path.join(a.ckpt_dir, f"epoch{chosen:04d}.pth").replace("\\", "/")
    if not os.path.isfile(ckpt):
        raise SystemExit(f"选中的检查点不存在：{ckpt}")
    res = {"seed": a.seed, "key": KEY, "start": a.start, "values": {str(k): v for k, v in sorted(values.items())},
           "sources": {str(k): v for k, v in sorted(src.items())}, "selected_epoch": chosen,
           "selected_is_start": chosen == a.start, "extra_epochs_selected": chosen - a.start, "selected_ckpt": ckpt}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("values", "selected_epoch", "selected_ckpt")}))


if __name__ == "__main__":
    main()
