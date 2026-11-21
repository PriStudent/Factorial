"""Q-EVAL-1：Dome-DETR 测试步日志里打印的 AP（3 位小数）与 eval/ 的 AP 是否一致。
用法（经 run.py 运行）：--pair <测试步目录>:<eval 的 metrics.json> ... --out <metrics.json>
日志取 “IoU=0.50:0.95 | area=   all | maxDets=1500” 一行；两者在 3 位小数下相等记为一致。"""
import argparse
import json
import re
import sys

PAT = re.compile(r"Average Precision\s+\(AP\) @\[ IoU=0\.50:0\.95 \| area=\s+all \| maxDets=1500 \] = ([0-9.]+)")


def log_ap(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        m = PAT.findall(f.read())
    if len(m) != 1:
        raise SystemExit(f"{path}: 找到 {len(m)} 处匹配，期望 1 处")
    return float(m[0])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pair", action="append", required=True, help="<测试步目录>:<eval metrics.json>")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows = []
    for spec in a.pair:
        d, mj = spec.split(":", 1)
        dome = log_ap(d.rstrip("/\\") + "/log.txt")
        ev = json.load(open(mj, encoding="utf-8"))["metrics"]["AP"]
        rows.append({"test_dir": d, "eval_metrics": mj, "dome_log_ap": dome, "eval_ap": ev,
                     "abs_diff": abs(dome - ev), "equal_at_3_decimals": round(ev, 3) == dome})
    out = {"pairs": rows, "n_pairs": len(rows), "n_equal_at_3_decimals": sum(r["equal_at_3_decimals"] for r in rows),
           "max_abs_diff": max(r["abs_diff"] for r in rows)}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))
    return 0 if out["n_equal_at_3_decimals"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
