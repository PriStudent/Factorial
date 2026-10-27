"""环境自检：打印并记录会影响结果的版本与评测库默认参数。输出写到 envs/locks/<env>.check.json，须提交。

最重要的一项：faster_coco_eval_aitod.COCOeval_faster 的默认 areaRng / maxDets（Q-EVAL-2，F21）。
Dome-DETR 的 AitodCocoEvaluator 依赖这些默认值，而本项目没有在源码中读到它们。
"""
import argparse
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    a = p.parse_args()
    out = {"env": a.env, "python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda_available"] = torch.cuda.is_available()
        out["cuda"] = torch.version.cuda
        out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError as e:
        out["torch"] = f"未安装：{e}"
    for mod in ("torchvision", "faster_coco_eval", "faster_coco_eval_aitod", "mmcv", "mmdet", "numpy", "scipy"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "已安装（无 __version__）")
        except ImportError:
            out[mod] = None
    try:
        from faster_coco_eval_aitod import COCO, COCOeval_faster
        gt = COCO()
        gt.dataset = {"images": [{"id": 1, "width": 10, "height": 10}], "annotations": [],
                      "categories": [{"id": 1, "name": "x"}]}
        gt.createIndex()
        E = COCOeval_faster(gt, gt, iouType="bbox")
        out["faster_coco_eval_aitod_default"] = dict(areaRng=[list(map(float, r)) for r in E.params.areaRng],
                                                     maxDets=list(E.params.maxDets),
                                                     areaRngLbl=list(getattr(E.params, "areaRngLbl", [])))
        exp = [[0.0, 1e10], [0.0, 64.0], [64.0, 256.0], [256.0, 1024.0], [1024.0, 1e10]]
        out["matches_cocoapi_aitod"] = out["faster_coco_eval_aitod_default"]["areaRng"] == exp
    except Exception as e:  # noqa: BLE001
        out["faster_coco_eval_aitod_default"] = f"无法读取：{e!r}"
    os.makedirs(os.path.join(ROOT, "envs", "locks"), exist_ok=True)
    path = os.path.join(ROOT, "envs", "locks", f"{a.env}.check.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("已写入", os.path.relpath(path, ROOT), "——把 faster_coco_eval_aitod_default 的结果写入 STATUS（Q-EVAL-2）")


if __name__ == "__main__":
    main()
