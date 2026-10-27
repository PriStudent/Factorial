"""兼容入口：等同于 `scripts/launch_detr.py --repo dome -- <参数>`。

⚠ 状态：需要 GPU 服务器与 Dome-DETR 环境，本环境【未运行过】。
    torchrun --nproc_per_node=4 scripts/train_dome_geophys.py -c configs/dome/Dome-M-AITOD-nwdcost.yml --seed 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from launch_detr import main  # noqa: E402

if __name__ == "__main__":
    main(["--repo", "dome", "--"] + sys.argv[1:])
