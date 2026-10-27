"""P0 / Q1：确认 Dome-DETR 数据变换之后 targets 中仍有 orig_size（NWD 匹配代价需要原图像素坐标）。

  python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "Q1 orig_size" -- \
      python experiments/p0_check_targets.py --config configs/dome/Dome-M-AITOD-nwdcost.yml --out {out} \
      -u train_dataloader.dataset.img_folder=... train_dataloader.dataset.ann_file=...
⚠ 状态：需要 env-dfine 与 Dome-DETR，本环境【未运行过】。
依据：Dome-DETR@2dde3bc:src/data/dataset/coco_dataset.py:187（manifest dome.data.orig_size）。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "Dome-DETR"))
sys.path.insert(0, ROOT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("-u", "--update", nargs="*", default=[])
    a = p.parse_args()
    import geophys.adapters.dome_detr  # noqa: F401
    from src.core import YAMLConfig, yaml_utils
    cfg = YAMLConfig(a.config, **yaml_utils.parse_cli(a.update))
    res = {}
    for split in ("train_dataloader", "val_dataloader"):
        loader = getattr(cfg, split)
        it = iter(loader)
        rows = []
        for _ in range(a.batches):
            samples, targets = next(it)
            t0 = targets[0]
            rows.append(dict(keys=sorted(t0.keys()), image_shape=list(samples.shape),
                             orig_size=t0["orig_size"].tolist() if "orig_size" in t0 else None,
                             boxes_first=t0["boxes"][:2].tolist() if "boxes" in t0 else None))
        res[split] = rows
    res["orig_size_present_everywhere"] = all(r["orig_size"] is not None for v in res.values() if isinstance(v, list) for r in v)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
