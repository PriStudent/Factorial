"""实验 1 故障定位（描述性）：已训练的正控头在训练图像与 holdout 上的中心误差，BN 用运行统计量与用批内统计量各一次。"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.h12 import data as D  # noqa: E402
from experiments.h12 import refine as R  # noqa: E402
from experiments.h12.centre_gate import errors  # noqa: E402
from experiments.h12.model import Refiner  # noqa: E402
from experiments.h12.shift_control import as_dets, jitter  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--weights", action="append", required=True)
    p.add_argument("--n-images", type=int, default=700)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6, 0)
    sets = {}
    for split, seed in (("train_sub", a.seed), ("holdout", a.seed + 1)):        # 与 shift_control build 相同的噪声种子
        img_dir, ann = D.split_paths("aitodv2", split)
        gt = json.load(open(ann, encoding="utf-8"))
        anns, boxes = jitter(gt, seed)
        dets = as_dets(anns, boxes)
        ids = sorted({d["image_id"] for d in dets})
        keep = set(np.random.default_rng(a.seed).choice(ids, min(a.n_images, len(ids)), replace=False).tolist())
        sets[split] = ([d for d in dets if d["image_id"] in keep], {x["id"]: x["bbox"] for x in anns}, D.file_names(gt), img_dir)
    res = dict(n_images=a.n_images, seed=a.seed, models={})
    for path in a.weights:
        w = torch.load(path, map_location="cpu", weights_only=False)
        out = dict(arm=w["arm"], pos=w.get("pos", False))
        for mode in ("running_stats", "batch_stats"):
            model = Refiner(w["arm"], w["c"], w["n_cls"], w.get("pos", False))
            model.load_state_dict(w["state_dict"])
            if mode == "batch_stats":
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.track_running_stats, m.running_mean, m.running_var = False, None, None
            for split, (dets, g, fn, img_dir) in sets.items():
                new, _ = R.refine(model, dets, fn, img_dir, device=device, workers=4)
                out[f"{split}_{mode}"] = float(np.mean([errors(x["bbox"], g[x["gt_id"]])[0] for x in new]))
                out[f"{split}_before"] = float(np.mean([errors(x["bbox"], g[x["gt_id"]])[0] for x in dets]))
        res["models"][path] = out
        print(json.dumps(out), flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
