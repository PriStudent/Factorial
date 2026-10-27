# 数据协议

本文件规定：用哪些数据、放在哪里、怎么转换、怎么核对、每个数据集用哪个评测器。
所有关于第三方的陈述都有出处（见 `docs/research/source_audit.md` 的 F 编号）。没有出处的内容标为“未确认”，并在 `docs/STATUS.md` 登记。

## 1. 数据集与作用

| 规范名 | 作用 | 对应假设 | 评测器（第 5 节） | 状态 |
| --- | --- | --- | --- | --- |
| `synthetic_e1` | 已知亚像素真值，检验 GCM/PGBR 机制 | H1–H3 | `eval/` + `geophys/core_np/metrics.py` | 可用（代码生成） |
| `aitodv2` | 主数据集 | H4–H6 | AI-TOD 评测（`faster_coco_eval_aitod`） | 待下载 |
| `visdrone` | 泛化（航拍，多类，遮挡多） | H6 | COCO 评测 + 忽略区域过滤（dome 标注） | 待下载 |
| `sodad` | 泛化（驾驶/街景，水平框） | H6 | CFINet 合并 + `sodadeval` | 待下载 |
| `tinyperson` | 形状族外推（行人，非高斯形状） | H7 | TinyBenchmark 官方评测 | 待下载 |
| `sirst` | 红外真实图像：物理模型最接近成立的场景 | H7 | 框评测 + Pd（3 像素质心规则） | 已在本机实测转换 |
| `irstd1k` | 红外真实图像 | H7 | 同上 | 待下载 |
| `nudt_sirst` | 红外合成图像，只作可控对照，不作主结论 | H7 | 同上 | 待下载 |

## 2. 目录约定

```
data/
├── manifest.yaml            来源、公开数字（每个数字有出处）、规范布局          进 git
├── manifest.lock.json       实测统计 + 标注 sha256（verify_data.py --freeze 生成） 进 git，禁止手改
├── views.yaml               各基线要求的命名 → 规范文件的链接表                   进 git
├── raw/                     下载原样，禁止编辑（settings.json 拒绝编辑）
│   ├── aitod/images/{trainval,test}/            AI-TOD 官方工具输出（AI-TOD@7f56cb6:README.md Step 4）
│   ├── aitodv2_ann/                             AI-TOD-v2 标注下载
│   ├── visdrone/VisDrone2019-DET-{train,val,test-dev}/{images,annotations}/
│   ├── sodad/{Images,Annotations}/
│   ├── tinyperson/tiny_set/                     TinyBenchmark 布局
│   ├── sirst/{images,masks,idx_427}/            sirst 仓库的 images.zip、masks.zip、idx_427/
│   └── irstd_basic/<包内目录名>/{images,masks,img_idx}/   BasicIRSTD 打包下载
├── coco/<规范名>/            规范版本：所有本项目代码只读这里
│   ├── annotations/{trainval,test}.json        （VisDrone 另有 *_dome.json）
│   └── images/{trainval,test}/                  链接到 raw
├── work/                    可重建的中间产物（SODA-D 切图、VisDrone 中间 JSON）
└── views/<基线>/             全部是链接（make_views.py 生成），满足各仓库的固定命名
```

规则：
- 本项目代码只读 `data/coco/`（TinyPerson、SODA-D 例外，见第 4 节）；基线只读 `data/views/`。
- 规范标注只有一份。视图是链接，`make_views.py --check` 保证链接不悬空、指向正确；`verify_data.py` 锁定规范标注的 sha256，因此所有基线读到的是同一份字节。
- 数据根目录可用环境变量 `GEOPHYS_DATA` 改到大容量磁盘；所有脚本都遵守。

## 3. 研究决定（会影响结果的处理，全部显式记录）

| 编号 | 决定 | 理由 | 出处 |
| --- | --- | --- | --- |
| D-AITOD-1 | 只用 v2 标注；任何 v1 上的公开数字不与本项目 v2 结果放在同一张表里比较 | HS-FPN、DyFrDet、SFDNet 的配置读的是 v1（F5–F7） | source_audit F5–F7 |
| D-AITOD-2 | trainval 训练、test 评测；无独立验证集，**不得用 test 选超参数**。超参数只在 trainval 内部划出的验证子集上选（`scripts/data/` 中新增划分脚本时须登记种子） | 避免用测试集调参 | — |
| D-AITOD-3 | 受控对比（本方法 vs 全部基线）中，训练期的验证集一律是 trainval 的 5% 留出集（`make_holdout.py`，seed 0，按图像），训练用其余 95%（`train_sub.json`）；test 只在训练结束后评测一次。同时报告 `last.pth` 与按留出集选出的 `best_stg2.pth`。官方协议（验证集 = test）只用于 P0 复现公开数字，结果标注“官方协议” | Dome-DETR 训练中会重新加载验证集最好的权重（F24），官方配置的验证集就是 test | F24 |
| D-VIS-1 | trainval = train + val；test = test-dev。规范标注用 `dome` 协议（类别 0 忽略区域以 iscrowd=1 保留，丢弃 11 others）；统一评测时先删除与忽略区域 IoF ≥ 0.5 的检测，再做 COCO 评测，maxDets = [1,10,100,500]（与 Dome-DETR 的 VisdroneCocoEvaluator 相同，F20）。`clean` 协议（再丢弃忽略区域）另存为 `*_clean.json`，只用于 BUTR 等基线的训练与复现 | 两个基线的转换不同（F9）；VisDrone 有大量忽略区域，不过滤会把落在其中的正确检测记为误检；所有方法必须在同一份标注、同一规则下评测 | F9、F20；`tests/test_data.py` 与两个原脚本逐条比对 |
| D-VIS-2 | BUTR 文档中的 `VisDrone2019-DET_test_coco_moderate.json` 做法未公开，本项目不复现该文件；BUTR 的 VisDrone 数字只作参考，不作对比 | 无法核实 | BUTR docs/data.md:28 |
| D-SODA-1 | 训练用 CFINet 切图（800×800，步长 150，模板参数不改）；评测在原图上合并后用 `sodadeval` | 官方评测路径（F10、F11） | CFINet@45af342 |
| D-TP-1 | TinyPerson 直接使用 TinyBenchmark 的切片标注与目录；评测只用其官方评测（IoU 0.25/0.5/0.75，忽略区域按 IoD） | 统一 COCO 评测会给出不同数字（F12） | TinyBenchmark@5a2393e |
| D-IR-1 | 红外目标 = 掩膜的 8 连通域 | 与 BasicIRSTD 的目标定义一致（F13） | BasicIRSTD@95650c3:metrics.py:47 |
| D-IR-2 | 框 = 连通域外接矩形（像素边界），area = w·h；连通域像素数另存 `mask_area` | 尺寸分档与航拍数据一致 | `scripts/data/irstd_to_coco.py` |
| D-IR-3 | 掩膜阈值 127 | 官方掩膜取值 {0,255} | 同上 |
| D-IR-4 | 掩膜尺寸与图像不一致时默认报错；SIRST 显式加 `--resize-mismatched`（只影响 Misc_111） | 实测 1/427 不一致（F19） | 同上 |
| D-IR-5 | SIRST 不使用 XML 框（每图只有 1 个外接全部目标的框） | 实测（F19） | 同上 |
| D-IR-6 | SIRST 划分用官方 `idx_427/trainval.txt` 与 `test.txt`（实测 341 + 86 = 427）；NUDT-SIRST、IRSTD-1K 用 BasicIRSTD 包内的 `img_idx/train_*.txt`、`test_*.txt` | 官方划分 | sirst@9ad1a3f；BasicIRSTD README:50-79 |
| D-IR-7 | 框检测不报告像素级 Fa；报告 Pd（3 像素质心规则）与每图误检数 | 像素级 Fa 对框不适用（F13） | BasicIRSTD metrics.py:47-70 |

## 4. 逐数据集准备步骤

每个数据集都走同样五步，任何一步失败都停下，在 STATUS 记录：

```bash
# 1) 人工下载到 data/raw/<...>（第 2 节的位置）；不得猜测下载链接以外的来源
# 2) 转换到规范版本
bash scripts/data/prepare.sh <规范名>
# 3) 核对：存在性、图像缺失、公开数字
python scripts/verify_data.py --only <规范名>
# 4) 人工核对输出（数字与 manifest 的 expected 一致；不一致先写 STATUS），然后锁定并提交
python scripts/verify_data.py --freeze && git add data/manifest.lock.json && git commit -m "data: lock <规范名>"
# 5) 建立基线视图并核对
python scripts/data/make_views.py && python scripts/data/make_views.py --check
```

各数据集的特别说明：

- **aitodv2**：先按 AI-TOD README 用 `aitodtoolkit/generate_aitod_imgs.py` 合成图像（需要 xView 训练集）。v2 标注的文件名未在来源中写明，运行前设置：
  `export AITODV2_TRAINVAL_JSON=... AITODV2_TEST_JSON=...`。核对：图像总数应为 28,036（F17）。
- **visdrone**：`prepare.sh` 生成 `trainval.json`/`test.json`（dome 协议）与 `*_clean.json`。核对：trainval + test = 8,629 张。train 与 val 的文件名若冲突，`link_images.py` 会报错（不会覆盖）。
- **sodad**：`prepare.sh` 只生成三份切图配置；切图本身在 `env-mmdet2` 中运行 CFINet 的脚本（`prepare.sh` 会打印命令）。原图是否按划分分子目录未确认（Q-DATA-1），先查看下载内容，若是则 `export SODAD_PER_SPLIT=1`。
- **tinyperson**：只检查文件是否齐全，不转换。
- **sirst**：已在本机实测：trainval 341 图 / 424 目标，test 86 图 / 109 目标，Misc_111 掩膜被缩放。
- **nudt_sirst / irstd1k**：BasicIRSTD 包内目录名以下载为准；与默认名（`NUDT-SIRST`、`IRSTD-1K`）不同时改 `prepare.sh` 的 case 分支并在 STATUS 记录。IRSTD-1K 核对：1,001 张（F15）。

## 5. 评测器与数据集的对应（论文中的每个数字必须注明用的哪个）

| 数据集 | 主指标 | 评测器 | 本项目入口 |
| --- | --- | --- | --- |
| aitodv2 | AP, AP50, AP75, AP_vt, AP_t, AP_s, AP_m | `faster_coco_eval_aitod` 的 `COCO` + `COCOeval_faster`，尺寸档与 Dome-DETR 一致 | `python -m eval.evaluate --dataset aitodv2 ...` |
| visdrone | AP, AP50, AP75, AP_s/m/l | `faster_coco_eval`，忽略区域 IoF≥0.5 过滤，maxDets 500（D-VIS-1） | 同上 `--dataset visdrone` |
| sodad | AP, AP50, AP75, AP_eS/rS/gS/N | CFINet `merge_dets` + `sodadeval` | 只能在 env-mmdet2 中运行 CFINet 的 `tools/test.py`（第 6 节） |
| tinyperson | AP50_tiny 等（官方） | TinyBenchmark 官方 | 只能在其环境中运行 |
| 红外三集 | 框 AP + Pd（3 像素）+ 每图误检 | `eval/` | `--dataset sirst` 等 |
| 全部 | 定位附加指标：IoU 分布（按尺寸档）、中心/尺度误差、背景误检、配对自助法置信区间 | `eval/extras.py` | 自动附加 |

## 6. 与基线仓库评测的一致性检查（P0 必做）

1. 同一个 Dome-DETR 权重：Dome-DETR 自带评测 vs `eval/evaluate.py`，AP 必须一致到小数点后 3 位，否则先查原因（Q-EVAL-1）。
2. 同一个权重：单卡 vs 多卡评测（核实 F3）。
3. VisDrone：同一权重分别用“dome 标注 + 忽略过滤”与“clean 标注、不过滤”评测，差值写入 claims（说明协议影响有多大；BUTR 的 VisDrone 数字属于后一类）。
4. AI-TOD：`faster_coco_eval_aitod` 的 `COCOeval_faster` 默认 areaRng/maxDets 未在已读源码中确认（Dome 的 AitodCocoEvaluator 不设置它们，Q-EVAL-2）。`eval/evaluate.py` 运行时打印实际参数并与 `metrics.AITOD_AREA_RANGES` 比较，不一致即失败。

## 7. 未决问题（同步在 STATUS）

- Q-DATA-1 SODA-D 原图目录是否按划分分子目录。
- Q-DATA-2 BasicIRSTD 包内 SIRST-v1 的测试划分是否等于 sirst 官方 `idx_427/test.txt`；不等时，红外基线的公开数字不能与本项目直接比较。
- Q-DATA-3 AI-TOD-v2 标注下载的原始文件名。
