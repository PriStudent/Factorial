#!/usr/bin/env bash
# env-dino：DQ-DETR。命令逐字来自 DQ-DETR@c524679:install.sh（全文）。
# ⚠ 未运行过。install.sh 中的 `cd models/dqdetr/ops` 需在 DQ-DETR 仓库根目录执行；本脚本在 work/ 下的副本中编译，
#   以免在 third_party/ 中产生编译产物（third_party 只读）。
set -euo pipefail
cd "$(dirname "$0")/.."
conda create -n env-dino python=3.10 -y   # install.sh 未写 Python 版本：此处 3.10 为本项目选择（STATUS 登记）
eval "$(conda shell.bash hook)"
conda activate env-dino
rm -rf work/dqdetr && mkdir -p work && git -C third_party/DQ-DETR archive HEAD | (mkdir -p work/dqdetr && tar -x -C work/dqdetr)
cd work/dqdetr
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install cython
pip install -r requirements.txt
conda install -c conda-forge libstdcxx-ng -y
pip install cython==0.29.36
pip install "git+https://github.com/jwwangchn/cocoapi-aitod.git#subdirectory=aitodpycocotools"
cd models/dqdetr/ops
python setup.py build install
python test.py   # 原文注释：should see all checking is True
cd ../../../../..
pip freeze > envs/locks/env-dino.txt
