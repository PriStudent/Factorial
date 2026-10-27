#!/usr/bin/env bash
# env-mmdet2：mmdet-aitod（MMDetection 2.24.1，含 NWD-RKA）、HS-FPN（放入 mmdet-aitod 运行）、CFINet（2.26.0）。
# 来源：mmdet-aitod@e3e5671:README.md:45-56（先装 cocoapi-aitod，再 `pip install -r requirements/build.txt; python setup.py develop`）；
#       CFINet@45af342:README.md:32-34（`pip install -v -e .`）；HS-FPN README：MMDetection 2.24.1、PyTorch 1.7.1、CUDA 11.0、torch_dct 0.1.6。
# 两个 mmdet 版本（2.24.1 与 2.26.0）不能以 develop 方式同时装进一个环境：CFINet 另建 env-mmdet2-cfinet（同样步骤）。
# torch/mmcv-full 的具体版本这些 README 没有给全：在服务器上选择后写入 STATUS（Q6）。
# ⚠ 未运行过。setup.py develop 会在源码目录写文件，因此在 work/ 下的副本中安装，不在 third_party/ 中。
set -euo pipefail
cd "$(dirname "$0")/.."
conda create -n env-mmdet2 python=3.8 -y   # 版本为本项目选择（2.24.1 支持的范围内），STATUS 登记
eval "$(conda shell.bash hook)"
conda activate env-mmdet2
echo "先安装 torch 与对应的 mmcv-full（版本写入 STATUS Q6），再继续"
pip install "git+https://github.com/jwwangchn/cocoapi-aitod.git#subdirectory=aitodpycocotools"
rm -rf work/mmdet-aitod && mkdir -p work/mmdet-aitod && git -C third_party/mmdet-aitod archive HEAD | tar -x -C work/mmdet-aitod
cd work/mmdet-aitod/mmdet-nwdrka
pip install -r requirements/build.txt
python setup.py develop
cd ../../..
pip freeze > envs/locks/env-mmdet2.txt
