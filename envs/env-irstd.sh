#!/usr/bin/env bash
# env-irstd：SDS-Net、BasicIRSTD。命令逐字来自 SDS-Net@d239618:README.md:78-87。
# ⚠ 未运行过。
set -euo pipefail
cd "$(dirname "$0")/.."
conda create -n env-irstd python=3.8 -y
eval "$(conda shell.bash hook)"
conda activate env-irstd
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
pip install einops ml_collections thop
pip install scikit-image Pillow opencv-python
pip install tensorboard tqdm matplotlib
pip install -r requirements-core.txt pyyaml
pip freeze > envs/locks/env-irstd.txt
