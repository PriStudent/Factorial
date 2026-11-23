"""评测代价实测（H12 设计步骤 0b，STATUS Q-V2-1）：与 eval.compare 相同的加载方式，测
  - 两份预测各自 evaluate() 的时间；
  - 向量化 accumulate 在 --n-resample 个按图重采样上的平均时间（与 paired_bootstrap_multi 同一随机数生成方式）；
  - 原循环版本（_accumulate_loop）在前 --check-loop 个重采样上的时间，以及两者 precision/recall 是否逐位相同；
  - 进程峰值内存（psutil peak_wset，Windows；两份评测同时在内存，即一次比较的规模）。
外推：一次比较 = 2 × n_boot × 每次 accumulate 时间（+ 两次 evaluate），按 1000 与 500 次各给一个值。外推不是实测。

  python scripts/run.py --phase P2 --hypothesis H12 --seed 0 --note "step 0b: accumulate cost, test" -- \\
      python experiments/bench_accumulate.py --dataset aitodv2 --pred-a <pred> --pred-b <pred> --out {out}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import extras  # noqa: E402
from eval.evaluate import DATASETS, ROOT, sha256  # noqa: E402
from eval.np_cocoeval import COCOEvalNP  # noqa: E402


def peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / 2 ** 30
    except Exception:  # noqa: BLE001
        return None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    p.add_argument("--pred-a", required=True)
    p.add_argument("--pred-b", required=True)
    p.add_argument("--gt")
    p.add_argument("--n-resample", type=int, default=5)
    p.add_argument("--check-loop", type=int, default=1, help="其中前几个重采样也用原循环版本算，核对逐位相同并计时")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rel, pfn, ignore, _ = DATASETS[a.dataset]
    gt_path = a.gt or os.path.join(os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data")), rel)
    gt = json.load(open(gt_path, encoding="utf-8"))
    Es, t_eval = [], []
    for path in (a.pred_a, a.pred_b):
        d = json.load(open(path, encoding="utf-8"))
        if ignore:
            d = extras.filter_ignore_regions(gt, d, 0.5)
        t0 = time.perf_counter()
        Es.append(COCOEvalNP(gt, d, pfn()).evaluate())
        t_eval.append(time.perf_counter() - t0)
        del d
    E = Es[0]
    rng = np.random.default_rng(a.seed)
    ids = np.array(E.img_ids)
    t_vec, t_loop, identical = [], [], []
    for r in range(a.n_resample):
        s = ids[rng.integers(0, len(ids), len(ids))]
        t0 = time.perf_counter()
        acc = E.accumulate(s)
        t_vec.append(time.perf_counter() - t0)
        if r < a.check_loop:
            t0 = time.perf_counter()
            ref = E._accumulate_loop(s)
            t_loop.append(time.perf_counter() - t0)
            identical.append(bool(np.array_equal(acc["precision"], ref["precision"]) and np.array_equal(acc["recall"], ref["recall"])))
            print(f"resample {r}: vectorized {t_vec[-1]:.1f} s, loop {t_loop[-1]:.1f} s, identical {identical[-1]}", flush=True)
        else:
            print(f"resample {r}: vectorized {t_vec[-1]:.1f} s", flush=True)
    full_vec, full_loop = E.accumulate(), E._accumulate_loop()
    identical_full = bool(np.array_equal(full_vec["precision"], full_loop["precision"]) and np.array_equal(full_vec["recall"], full_loop["recall"]))
    mean_vec = float(np.mean(t_vec))
    res = dict(dataset=a.dataset, gt_sha256=sha256(gt_path), pred_a=a.pred_a, pred_a_sha256=sha256(a.pred_a),
               pred_b=a.pred_b, pred_b_sha256=sha256(a.pred_b), n_images=len(ids),
               t_evaluate_s=t_eval, t_accumulate_vectorized_s=t_vec, t_accumulate_loop_s=t_loop,
               mean_accumulate_vectorized_s=mean_vec, mean_accumulate_loop_s=float(np.mean(t_loop)) if t_loop else None,
               identical_resamples=identical, identical_full=identical_full, all_identical=bool(all(identical) and identical_full),
               peak_memory_gb=peak_gb(),
               extrapolated_compare_h={"1000": (2 * 1000 * mean_vec + sum(t_eval)) / 3600,
                                       "500": (2 * 500 * mean_vec + sum(t_eval)) / 3600})
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("mean_accumulate_vectorized_s", "mean_accumulate_loop_s", "all_identical",
                                          "peak_memory_gb", "extrapolated_compare_h")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
