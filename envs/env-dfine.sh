#!/usr/bin/env bash
# env-dfine：Dome-DETR（开发基座）、本方法、BUTR 重建版、D-FINE/DEIM 小目标配置。
# 命令逐字来自 Dome-DETR@2dde3bc:README.md:61-63；BUTR 的精确环境见 BUTR@e90f918:docs/environment.md:26-35。
# 两者 Python 版本不同（3.11.9 vs 3.10.14）。本项目以 Dome-DETR 的为准（基座），BUTR 重建版在同一环境中运行，
# 若 BUTR 公开权重的评测与 README 差距 > 0.5 AP，再按 BUTR 的精确环境另建 env-butr 复核（STATUS 登记）。
# ⚠ 未在本项目环境运行过（无 GPU）。在 GPU 服务器上运行后，把 envs/locks/env-dfine.txt 提交。
set -euo pipefail
cd "$(dirname "$0")/.."
conda create -n env-dfine python=3.11.9 -y
eval "$(conda shell.bash hook)"
conda activate env-dfine
# requirements.txt 只写 torch>=2.0.1 等下界（Dome-DETR requirements.txt:1-2）；须先装与本机 CUDA 匹配的 torch/torchvision
echo "先按本机 CUDA 安装 torch/torchvision（官网命令），再继续。已安装则忽略。"
pip install -r third_party/Dome-DETR/requirements.txt
pip install -r requirements-core.txt pyyaml
python envs/check_env.py --env env-dfine
pip freeze > envs/locks/env-dfine.txt
echo "完成。提交 envs/locks/env-dfine.txt"
