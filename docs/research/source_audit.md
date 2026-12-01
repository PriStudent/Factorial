# 源头核查记录（2026-10-27）

本文件记录从第三方仓库与数据集仓库**原文**中查到的事实，每条写明出处（仓库@提交:文件:行号）。
后续文档中关于第三方的陈述，凡不在此处或 `third_party/extraction_manifest.yaml` 中的，都视为未核实。

## A. 影响研究设计的发现

| 编号 | 发现 | 出处 | 处理 |
| --- | --- | --- | --- |
| F1 | BUTR 已被 NeurIPS 2026 接收（此前误记为 arXiv 预印本） | BUTR@e90f918:README.md:20 | 更新 related_work_log |
| F2 | BUTR 仓库**无法导入**：`src/__init__.py` 执行 `from . import data`，但 `.gitignore` 的 `data/` 规则把 `src/data/` 排除在提交之外，仓库中不存在该目录 | BUTR@e90f918:src/__init__.py:6；.gitignore 中 `data/` | BUTR 及其中的 D-FINE/DEIM 小目标配置只能“重建后运行”：用 Dome-DETR@2dde3bc 的 `src/data` 覆盖（Dome-DETR 的 `src/data` 定义了 BUTR 配置用到的全部 16 个组件名，但参数兼容性未验证）。结果一律标注“重建版” |
| F3 | BUTR 称官方 Dome-DETR 多卡评测似乎只统计 rank 0 | BUTR@e90f918:README.md:197 | 读代码未能确认：Dome-DETR 的 `AitodCocoEvaluator.synchronize_between_processes` 调用 `merge` → `dist_utils.all_gather`（Dome-DETR@2dde3bc:src/data/dataset/coco_eval_aitod.py:73,192-194）。P0 必须用同一权重做单卡/多卡评测对比 |
| F4 | HS-FPN 中 `@NECKS.register_module()` 被注释掉，按 README 只复制文件、加 import 不会注册 | HS-FPN@d7be73e:hs_fpn.py:208 | 本项目用 `custom_imports` 加载自己的注册模块，不改第三方文件 |
| F5 | HS-FPN 名为 `aitodv2_detectors_r50_baseline_1x.py` 的配置实际读取 AI-TOD **v1** 标注 `aitod_trainval_v1.json` | HS-FPN@d7be73e:config_hsfpn/aitodv2_detectors_r50_baseline_1x.py:231-233 | 其论文数字为 v1，与 v2 不可比；v2 上必须用派生配置重训 |
| F6 | DyFrDet 提供的配置读取 AI-TOD **v1**；仓库内另有未被使用的 v2 数据配置 | DyFrDet@057a787:mmdet-dyfrdet/configs/_base_/datasets/aitod_detection.py:36；aitodv2_detection.py:35 | 同 F5 |
| F7 | SFDNet 的 AI-TOD 配置读取 v1 标注 | SFDNet@7d0dd44:detection/configs/_base_/datasets/aitod-detection.py:31 | 同 F5 |
| F8 | DyFrDet 安装说明要求修改已安装 mmcv 的 runner 源码（插入 `data_batch['epoch'] = self.epoch`） | DyFrDet@057a787:README.md:159-165 | 仅在其独立环境中按原说明执行，并在环境记录中写明 |
| F9 | VisDrone 转换：Dome-DETR 的脚本保留类别 0（忽略区域）并以 category_id 0 写入；BUTR 的脚本丢弃类别 0 与 11；BUTR 文档称论文测试标注 `VisDrone2019-DET_test_coco_moderate.json` 需另行准备，但仓库未给出做法 | Dome-DETR@2dde3bc:tools/dataset/visdrone2coco.py:57-65；BUTR@e90f918:tools/dataset/visdrone2coco.py:64-66；BUTR docs/data.md:28 | 本项目转换脚本可复现两种协议（已与原脚本比对），另设统一协议（见数据文档 D-VIS-1） |
| F10 | SODA-D 评测不是普通 COCO：子图预测平移回原图、NMS 合并，再用专用评测器 | CFINet@45af342:mmdet/datasets/sodad.py:394-445；mmdet/datasets/sodad_eval/sodadeval.py | SODA-D 统一用 CFINet 的合并与评测路径 |
| F11 | CFINet 切图说明提到 `split_val.json`、`split_test.json`，但仓库只有 `split_train.json` | CFINet@45af342:tools/img_split/README.md；tools/img_split/split_configs/ | 本项目按 split_train.json 的格式生成 val/test 配置 |
| F12 | TinyPerson 官方评测使用 IoU 0.25/0.5/0.75、忽略区域按 IoD 处理、`evaluate_standard='tiny'` | TinyBenchmark@5a2393e:TOV_mmdetection/configs2/_base_/datasets/TinyPerson/TinyPerson_detection_640x512.py:69-82 | TinyPerson 必须用其官方评测，不能用统一 COCO 评测替代 |
| F13 | 红外目标定义为 8 连通域（`connectivity=2`），质心距离 < 3 像素算检出；Fa 为像素级 | BasicIRSTD@95650c3:metrics.py:47-70 | 掩膜转框用同样的 8 连通；本项目的 Pd 用同样的 3 像素规则；像素级 Fa 对框检测不适用，改报每图误检数，并在论文中说明 |
| F14 | FSDETR 已被 IJCNN 2026 接收；README 无运行说明 | FSDETR@5afd5fc:README.md | 运行方式需从其 train.py 读取后再写卡片 |
| F15 | IRSTD-1k 官方仓库写明 1,001 张图 | ISNet@b08e008:README.md | 解决 1000/1001 冲突：以 1001 为准 |
| F16 | SIRST 作者要求不要称其为 NUAA-SIRST | sirst@9ad1a3f:README.md | 本项目称 SIRST（文献中常称 NUAA-SIRST） |
| F17 | AI-TOD：8 类、700,621 个实例、28,036 张图；完整数据需用 xView 训练集 + AI-TOD_wo_xview 经官方工具合成 | AI-TOD@7f56cb6:README.md | 写入数据清单 |
| F19 | SIRST 每个 XML 文件只有 1 个框，是图中全部目标的外接框（427 个文件均为 1 个 object）；69 张图的掩膜有多个 8 连通域（如 Misc_121 有 6 个目标被一个 XML 框包住）。另有 1 张图（Misc_111）掩膜尺寸与图像不一致 | 本项目在 sirst@9ad1a3f 的 images.zip / masks.zip 上实测（scripts/data/irstd_to_coco.py） | 不使用 XML 框；以掩膜连通域为目标（与 BasicIRSTD 的目标定义一致）；Misc_111 按 D-IR-4 处理 |
| F18 | mmdet-aitod 的 AI-TOD-v2 标注文件名为 `small_trainval_v2_2.0.json` / `small_test_v2_2.0.json`；Dome-DETR/BUTR/DQ-DETR 用 `aitodv2_trainval.json` / `aitodv2_test.json` | mmdet-aitod@e3e5671:mmdet-nwdrka/configs_nwdrka/_base_/datasets/aitodv2_detection.py:35-45；DQ-DETR@c524679:datasets/coco.py:630-633 | 本项目只保存一份规范文件，用链接满足各仓库的命名，并用哈希核对两者为同一内容 |

## B. 各仓库的官方命令（逐字转录，出处见行号）

| 仓库 | 安装 | 训练 | 测试 |
| --- | --- | --- | --- |
| Dome-DETR | README.md:61-63：`conda create -n dome python=3.11.9`；`pip install -r requirements.txt` | README.md:100：`bash dist_train.sh`（需按需修改脚本参数） | README.md:70：`bash dist_test.sh` |
| BUTR | README.md:138-140；精确环境见 docs/environment.md:26-35 | README.md:157-158：`torchrun --nproc_per_node=8 --master_port=7777 train.py -c configs/models/BUTR-L-AITOD.yml --seed 0` | README.md:176-178：`... train.py -c <yml> --test-only -r <ckpt> -u val_dataloader.total_batch_size=8` |
| DQ-DETR | README.md:21-23 与 install.sh（torch 2.4.0 cu124、cocoapi-aitod） | README.md:35：`bash scripts/DQ.sh /path/to/your/dataset` | README.md:29：`bash scripts/DQ_eval.sh <dataset> <checkpoint>` |
| mmdet-aitod | README.md:52-56（MMDetection 2.24.1，cocoapi-aitod） | MMDetection 标准 `tools/train.py <config>` | MMDetection 标准 `tools/test.py` |
| mmdet-rfla | README.md:28-32 | 同上 | 同上 |
| HS-FPN | README.md：MMDetection 2.24.1、PyTorch 1.7.1、CUDA 11.0、torch_dct 0.1.6 | README.md:81：`python tools/train.py config_hsfpn\cascade_rcnn_r50_aitod.py`（在 MMDetection 中） | — |
| DyFrDet | README.md:129-151（torch 1.11.0+cu113、mmcv-full 1.5.0 或 1.7.2） | README.md:219-220：`cd mmdet-dyfrdet; python tools/train.py configs/dyfrdet/aitod_detector_dyfrdet_star_2x.py --work-dir DyFrDet_Star` | — |
| SFDNet | README.md:145-171（torch 2.0.1 cu118、自编译 selective_scan 与 dwconv2d、MMDetection 3.3.0、自带 mmcv 2.1.0 wheel） | 未在 README 代码块中给出 | — |
| CFINet | README.md:32-34 | README.md:41：`python ./tools/train.py ${CONFIG_FILE}` | README.md:52：`python ./tools/test.py ${CONFIG_FILE} ${WORK_DIR} --eval bbox` |
| SDS-Net | README.md:77-87 | README.md：`python train.py`（参数 --dataset_names、--epochs 等） | `python test.py` |
| BasicIRSTD | — | README.md：`python train.py --model_names <M> --dataset_names <D>` | — |
| RF-DETR | docs/learn/train/index.md：`pip install "rfdetr[train]"` | 同文件：`RFDETRMedium().train(dataset_dir=..., epochs=..., batch_size=..., lr=..., output_dir=...)`；数据需为 `train/valid/test/_annotations.coco.json` | — |

## C. 各数据集的官方来源与格式

| 数据集 | 来源 | 格式 | 出处 |
| --- | --- | --- | --- |
| AI-TOD-v2 | 图像：AI-TOD 官方工具合成（xView + AI-TOD_wo_xview）；或 DQ-DETR README 提供的整理版；v2 标注：mmdet-aitod README 的 Google Drive | COCO JSON | AI-TOD README；Dome-DETR README:78-79；mmdet-aitod README |
| VisDrone2019-DET | 官方 README：train 1.44 GB、val 0.07 GB、test-dev 0.28 GB（含标注），百度/Google Drive | 每图一个 txt：`x,y,w,h,score,category,truncation,occlusion`；类别 0 为忽略区域、11 为 others | VisDrone README:25-31；两个转换脚本 |
| SODA-D | 官方主页；OneDrive / 百度网盘 | 原图 + JSON，需切图为 800×800、步长 150 | CFINet README:16；tools/img_split/README.md |
| TinyPerson | 官方站 / 百度网盘 / Google Drive | COCO 风格 JSON，含 ignore、uncertain、dense 等属性 | TinyBenchmark dataset/README.md；TinyPerson_annotation.md |
| SIRST | GitHub 仓库内 images.zip（14.4 MB）、masks.zip（0.6 MB），划分在 idx_427/ | 图像 + 二值掩膜 png | sirst README 与仓库文件列表 |
| NUDT-SIRST | 百度网盘（提取码 nudt）；1:1 划分文件在 DNANet 仓库 dataset/NUDT-SIRST/50_50/ | 图像 + 掩膜 png，256×256，合成数据 | DNANet README:21,50 |
| IRSTD-1k | Google Drive / 139 云盘 | 图像 + 掩膜 | ISNet README |
| 三个红外集合的统一布局 | BasicIRSTD 提供打包下载 | `images/`、`masks/`、`img_idx/train_<名>.txt`、`img_idx/test_<名>.txt` | BasicIRSTD README:50-79 |

## D. 评测协议补充（2026-10-27，读 Dome-DETR@2dde3bc 源码）

| 编号 | 发现 | 出处 | 处理 |
| --- | --- | --- | --- |
| F20 | Dome-DETR 的 VisDrone 评测器先删除与忽略区域（category_id 0 / iscrowd / ignore）IoF ≥ 0.5 的检测，再评测；maxDets = [1,10,100,500]，areaRng 为 COCO 标准三档 | src/data/dataset/coco_eval_visdrone.py:27-34,134,222-226,252-269,338-352 | 统一评测采用同一规则（D-VIS-1）；`eval/evaluate.py` 复现并测试 |
| F21 | Dome-DETR 的 AI-TOD 配置使用 `AitodCocoEvaluator`（coco_eval_aitod.py），它**不**设置 areaRng/maxDets，用 `faster_coco_eval_aitod.COCOeval_faster` 的默认值；另一个类 `AitodCOCOeval_faster`（coco_eval_aitod_faster.py:28）写明 areaRng 为 all/0–8/8–16/16–32/32+、maxDets [1,100,1500]，但官方配置未用它 | configs/dataset/aitod_detection.yml:4；src/data/dataset/coco_eval_aitod.py:24-37；coco_eval_aitod_faster.py:23-29 | 库默认值须在 GPU 环境运行时读取确认（Q-EVAL-2） |
| F22 | `YAMLConfig.evaluator` 只接受白名单中的 evaluator 类型名，其他名字直接 NotImplementedError；`create` 用 `getattr(cfg["_pymodule"], 类型名)` 取类 | src/core/yaml_config.py:126-133；src/core/workspace.py:119 | 导出预测的评测器必须以 `AitodCocoEvaluator` 之名、`force=True` 注册，并在本项目模块中以同名属性暴露（geophys/adapters/dome_detr/export_eval.py） |
| F23 | `register(name=..., force=True)` 允许覆盖已注册的同名组件；类被登记为 schema，`_pymodule` 指向定义它的模块 | src/core/workspace.py:15-52,57-70 | 同上 |
| F24 | Dome-DETR 训练循环在 `epoch == stop_epoch` 时重新加载 `best_stg1.pth`（验证集 AP 最好的权重）继续训练；最好权重按验证集 AP 保存为 best_stg1/best_stg2。官方 AI-TOD/VisDrone 配置的验证集就是 test，因此**测试集信息进入了训练过程**，公开数字属于“测试集参与选模”的协议 | Dome-DETR@2dde3bc:src/solver/det_solver.py:70-73,143-151；configs/dataset/aitod_detection.yml:31-32 | D-AITOD-3：受控对比中训练期验证一律用 trainval 留出集；官方协议只用于复现公开数字，且结果标注“官方协议（测试集参与选模）” |
| F25 | AI-TOD 生成 xView 部分时，框经 `wwtool.xyxy2cxcywh` → 平移 → `wwtool.cxcywh2xyxy`；wwtool@efa3526（2019-12-23）中 `cx=(xmin+xmax)//2`、`xmax=cx+w//2`，整数框奇数宽（高）的右（下）边内移 1 px；wwtool@08d055d 起改为 `int(cx±w/2.0)`。AI-TOD 构建实际使用的 wwtool 版本未写明（未确认），由数据比对推断（P2-H14B-C1-*） | AI-TOD@7f56cb6:aitodtoolkit/generate_aitod_imgs.py:210,243；wwtool@efa3526:wwtool/transforms/bbox.py（xyxy2cxcywh、cxcywh2xyxy）；wwtool@2f462a3（HEAD）同文件:11-27 | H14-B §12；只读克隆于会话草稿区，未运行 |
