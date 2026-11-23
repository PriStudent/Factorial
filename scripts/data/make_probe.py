"""从训练划分里按图像随机抽 N 张作“训练图像探针”（H10，PROTOCOL v2）：同一检查点在**见过的**图像上的定位误差。

抽取方法与 make_holdout.py 相同：按 image id 排序后用 numpy default_rng(seed) 置换，取前 N 个。
图像 id、标注 id 与框保持原值，只做筛选。结果只由 (输入文件内容, N, seed) 决定；输入与输出的 sha256 写进 --out。
探针图像是训练图像的子集，**不得**用于调参或选模，只用于 H10 的诊断。

  python scripts/run.py --phase P1 --hypothesis H10 --seed 0 --note "train-probe split: 701 images of train_sub" -- \\
      python scripts/data/make_probe.py --ann <data>/coco/aitodv2/annotations/train_sub.json --n 701 \\
      --probe-out <data>/work/aitodv2/train_probe.json --out {out}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(coco, n, seed):
    ids = sorted(im["id"] for im in coco["images"])
    if not 0 < n < len(ids):
        raise ValueError(f"n={n} 对 {len(ids)} 张图不可用")
    keep = {ids[i] for i in np.random.default_rng(seed).permutation(len(ids))[:n]}
    return {"info": dict(coco.get("info", {}), probe=dict(n=n, seed=seed)),
            "images": [im for im in coco["images"] if im["id"] in keep],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
            "categories": coco["categories"]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ann", required=True, help="训练划分的标注（如 train_sub.json）")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probe-out", required=True, help="探针标注写到这里（数据盘 work/ 下，可重建）")
    p.add_argument("--out", required=True, help="metrics.json：计数与 sha256")
    a = p.parse_args(argv)
    pr = probe(json.load(open(a.ann, encoding="utf-8")), a.n, a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.probe_out)), exist_ok=True)
    json.dump(pr, open(a.probe_out, "w", encoding="utf-8"))
    res = dict(args=vars(a), ann_sha256=sha256(a.ann), probe_sha256=sha256(a.probe_out),
               n_images=len(pr["images"]), n_annotations=len(pr["annotations"]))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("n_images", "n_annotations", "probe_sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
