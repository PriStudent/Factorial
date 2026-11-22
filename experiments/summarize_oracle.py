"""汇总 P1 任务 3 的 oracle 结果（只读 outputs/ 中已有的 run，不做新实验）。

从 outputs/*/run_card.json 的 note 解析：数据集（AI-TOD holdout / VisDrone val）、κ、Δ、种子；
只取 exit_code==0、note 以 "oracle" 开头、Δ=0 的 run。对每个 (数据集, κ, 尺寸档) 给出：
  各种子 IoU≥0.75 命中率修正前/后、跨种子均值、均值变化量、最大变化量（>0 表示至少一个种子有提升）。
注意：同一种子在不同 κ 下用同一份抖动（种子决定抖动），所以“修正前”只随种子变化。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

BANDS = ["all", "verytiny", "tiny", "small", "medium"]


def collect(outputs_dir):
    runs = {}
    for d in sorted(glob.glob(os.path.join(outputs_dir, "*"))):
        try:
            c = json.load(open(os.path.join(d, "run_card.json"), encoding="utf-8"))
            m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
        except (OSError, ValueError):
            continue
        note = c.get("note") or ""
        if not note.startswith("oracle") or c.get("exit_code") != 0:
            continue
        k = re.search(r"kappa=([\d.]+) dil=([\d.]+)", note)
        if not k or float(k.group(2)) != 0.0:
            continue
        ds = "visdrone_val" if "VisDrone" in note else "aitod_holdout"
        summ = m.get("summary") or m.get("metrics", {}).get("summary") or m
        runs.setdefault((ds, k.group(1)), {})[int(c["seed"])] = (os.path.basename(d), summ)
    return runs


def summarize(runs):
    out = {}
    for (ds, kappa), by_seed in sorted(runs.items()):
        rec = {}
        for b in BANDS:
            seeds = sorted(s for s, (_, summ) in by_seed.items() if b in summ)
            bef = [by_seed[s][1][b]["hit75_before"] for s in seeds]
            aft = [by_seed[s][1][b]["hit75_after"] for s in seeds]
            dl = [a - x for a, x in zip(aft, bef)]
            rec[b] = {"seeds": seeds, "runs": [by_seed[s][0] for s in seeds],
                      "hit75_before": bef, "hit75_after": aft,
                      "mean_before": float(np.mean(bef)), "mean_after": float(np.mean(aft)),
                      "mean_delta": float(np.mean(dl)), "max_delta": float(np.max(dl)),
                      "n_boxes_seed_min": int(min(by_seed[s][1][b]["n"] for s in seeds))}
        out.setdefault(ds, {})["k" + kappa.replace(".", "p")] = rec     # 键里不能有点（claims 的 json_path 用点分隔）
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-dir", default="outputs")
    p.add_argument("--seed", type=int, default=0, help="仅为统一接口；汇总是确定性的，不使用随机数")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = summarize(collect(a.outputs_dir))
    if not res:
        raise SystemExit("没有找到符合条件的 oracle run")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"oracle_summary": res}, f, indent=2, ensure_ascii=False)
    for ds, ks in res.items():
        for k, rec in ks.items():
            print(ds, "kappa", k, "all: %.3f -> %.3f (mean delta %+.3f, max %+.3f, seeds %s)" % (
                rec["all"]["mean_before"], rec["all"]["mean_after"], rec["all"]["mean_delta"],
                rec["all"]["max_delta"], rec["all"]["seeds"]))


if __name__ == "__main__":
    main()
