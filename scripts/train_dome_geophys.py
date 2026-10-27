"""启动器：先注册本项目组件，再原样调用 Dome-DETR 的 train.py。不修改第三方代码。

⚠ 状态：需要 GPU 服务器与 Dome-DETR 环境，本环境【未运行过】。

示例（参数与 Dome-DETR 的 train.py 完全相同）：
    torchrun --nproc_per_node=4 scripts/train_dome_geophys.py \
        -c configs/dome/Dome-M-AITOD-nwdcost.yml --seed 0
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOME = os.path.join(ROOT, "third_party", "Dome-DETR")
sys.path.insert(0, DOME)
sys.path.insert(0, ROOT)

import geophys.adapters.dome_detr  # noqa: E402,F401  注册 NWDHungarianMatcher 等组件

sys.argv[0] = os.path.join(DOME, "train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
