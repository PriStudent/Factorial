# GeoPhys-Det 执行手册（逐步执行）

这份手册把整个研究从“克隆仓库”到“写论文”拆成可执行的步骤。每一步都写明：做什么、用什么命令、怎样确认做对了、结果写到哪里。
阶段细节在 `docs/phases/P*.md`，数据细节在 `docs/data/DATA_PROTOCOL.md`，基线细节在 `baselines/README.md`。本手册是总目录与总规则；几份文档冲突时，以本手册为准。

**研究的一句话**：在 Dome-DETR 上检验“几何证据只做精化 + 物理模型做 MAP 边界修正”能否在**受控协议**下提升小目标的定位质量（AP75、AP_vt、各尺寸档 IoU 命中率），且任何尺寸档都不下降；检验结论无论正负都登记。假设见 `docs/research/PROTOCOL.md`（H0–H7）。

---

## 1. 一次性准备

### 1.1 任何机器（CPU 即可）
```bash
git clone <本项目> geophys-det && cd geophys-det
pip install -r requirements-core.txt pyyaml
bash scripts/setup_third_party.sh all     # 15 个第三方仓库，锁定到 third_party/pins.tsv
bash scripts/setup_third_party.sh refs    # 测试真值：cocoapi、cocoapi-aitod → work/refs/
bash scripts/verify_all.sh
```
**确认**：除 “PyTorch 一致性” 与 “数据” 两项为 SKIP/WARN 外，其余全部 PASS。特别是：
- 第 3、10 步：`verify_manifest.py` 58 项、`verify_baselines.py` 40 项通过（第三方位置与基线数字逐行核对）
- 第 7 步：VisDrone 转换与 Dome-DETR、BUTR 原脚本逐条一致
- 第 8 步：`eval/` 与官方 cocoeval.py 逐元素一致（这一步若 SKIP，说明 `refs` 没拉取，必须先修好）

### 1.2 GPU 服务器
```bash
bash envs/env-dfine.sh                    # 主环境；其余环境在需要时再建（第 5 节）
conda activate env-dfine && bash scripts/verify_all.sh
```
**确认**：第 2 步 `test_torch_parity.py` 真正运行并 PASS。把 `envs/locks/env-dfine.txt`、`env-dfine.check.json` 提交。

### 1.3 数据根目录
数据大，放到大容量盘并设置 `export GEOPHYS_DATA=/大盘/geophys-data`（所有脚本都读这个变量）。目录结构与每个数据集的准备步骤：`docs/data/DATA_PROTOCOL.md` 第 2、4 节。

---

## 2. 防幻觉机制（每条规则都有自动检查）

| 风险 | 规则 | 自动检查（何时运行） | 人工必须做的事 |
| --- | --- | --- | --- |
| 编造第三方文件、类、行号 | 引用前先在锁定提交上 Grep；登记到 `third_party/extraction_manifest.yaml` | `verify_manifest.py`：在 `git show <commit>:<file>` 上核对锚点文本与行号（每次 `/verify`） | 新引用走 `/extract` |
| 记错基线的公开数字 | 只抄原文并写 `文件:行号` 到 `baselines/registry.yaml` | `verify_baselines.py`：该行必须包含该数字；权重链接同样核对（每次 `/verify`） | 本项目已靠它查出一处行号错误（DQ-DETR 53 行而非 54 行） |
| 第三方代码被悄悄改动 | `third_party/` 只读 | `verify_third_party.py` 检查 HEAD 与工作区 | — |
| 编造或记错实验结果 | 数字只来自 `scripts/run.py` 的输出 | `run.py` 拒绝在未提交的工作区运行，记录提交、pip freeze、数据锁哈希；`check_claims.py` 核对 claims 中的数字与 `metrics.json` 的 sha256 | 用 `/claim` 登记 |
| 数据被替换或下载不全 | 数据锁文件 | `verify_data.py`：图像数、标注数、类别、sha256 与锁文件比对；与公开数字比对 | 首次 `--freeze` 前人工核对 |
| 评测器实现错误 | 两套独立实现 | `tests/test_eval.py`：NumPy 实现与官方 cocoeval.py 原文件逐元素比对（含变异测试）；`eval.evaluate --backend both`：与 faster_coco_eval 比对 | P0 中至少一个真实预测文件 `--backend both` 通过 |
| 测试集泄漏 | 受控协议：训练期验证 = holdout；调参只看 holdout | `make_cmd.py` 默认受控协议；`tests/test_launch.py` 断言训练命令中不出现 test.json | `--note` 写明划分 |
| 不同方法评测口径不同 | 全部预测经 `eval/evaluate.py` | 基线与本方法走同一个 `make_cmd.py`、同一个导出评测器 | — |
| “提升”没有统计支持 | 配对自助法 95% 区间不含 0 才能说提升 | `eval.compare` 输出 `ci_excludes_0` | 3 个种子各比一次 |
| 文献发表状态写错 | 只登记打开过的页面 | — | `/lit-check`；`related_work_log.md` 写明出处行（如 BUTR README.md:20） |
| 未运行的代码被当成已验证 | 文件头写“未运行” | `verify_all` 的 SKIP 不算通过 | 在本会话看到测试输出前不得说“已验证” |
| 合成数据结论被外推 | `scope` 字段 | `check_claims.py` 检查 scope | 写作时写“在合成数据上” |

**当前哪些是已运行的、哪些不是**（不得混淆）：
- 已在 CPU 上运行并测试：`geophys/core_np/`、`geophys/synth.py`、`eval/`、`scripts/data/*`、`scripts/verify_*`、`scripts/run.py`、`scripts/check_claims.py`、`scripts/make_cmd.py`（只生成命令）、`scripts/launch_detr.py`（只测参数解析）、`scripts/baselines/reconstruct_butr.sh`、`experiments/pre1~3`（合成模式）
- **未运行**（需要 GPU / PyTorch）：`geophys/torch_ops/`、`geophys/adapters/dome_detr/*`、`experiments/p0_check_targets.py`、`envs/*.sh`、`scripts/baselines/fetch_ckpts.py`、所有训练

---

## 3. 每次会话的固定循环

1. 读 `docs/STATUS.md`（当前阶段、未决问题）→ 读对应 `docs/phases/P*.md`
2. `/verify`（`bash scripts/verify_all.sh`）：有 FAIL 先修，不得继续
3. 写代码 → 写测试 → 运行测试，看到输出（新的第三方引用先 `/extract`）
4. `git commit`（run.py 拒绝脏工作区）
5. 实验：`/run-exp <阶段> <假设> <种子> <命令>`；基线：`/run-baseline <名> <变体> <数据集>`
6. 读 `outputs/<ID>/log.txt` 与 `metrics.json`，原样报告数字与实验 ID
7. `/claim` 登记 → `python scripts/check_claims.py`
8. 更新 `docs/STATUS.md`；阶段结束 `/phase-gate P<n>`，等用户确认再进下一阶段
9. 阶段开始前、写论文前：`/lit-check`

---

## 4. 数据（摘要，细节见 DATA_PROTOCOL）

| 规范名 | 准备命令 | 关键核对 |
| --- | --- | --- |
| aitodv2 | `AITODV2_TRAINVAL_JSON=... AITODV2_TEST_JSON=... bash scripts/data/prepare.sh aitodv2` | 28,036 张；自动生成 holdout（5%，seed 0） |
| visdrone | `bash scripts/data/prepare.sh visdrone` | trainval + test = 8,629；规范标注为 dome 协议，另有 `*_clean.json` |
| sodad | `bash scripts/data/prepare.sh sodad`，再在 env-mmdet2 中运行 CFINet 切图 | 版本以实测为准 |
| tinyperson | `bash scripts/data/prepare.sh tinyperson`（只检查文件） | 评测用官方工具 |
| sirst / nudt_sirst / irstd1k | `bash scripts/data/prepare.sh <名>` | SIRST 427（已实测）；IRSTD-1K 1,001 |

每个数据集准备后：`verify_data.py --only <名>` → 人工核对 → `--freeze` → 提交锁文件 → `make_views.py` → `make_views.py --check`。

---

## 5. 阶段路线

| 阶段 | 内容 | 环境 | 主要命令 | 关口 |
| --- | --- | --- | --- | --- |
| P-1（已完成） | 合成预研究，确定设计变更 | CPU | `experiments/pre1、pre2 --synthetic` | 11 条 claims（scope: synthetic） |
| P0 | 环境、数据、评测核对；公开权重评测；Dome-DETR-M 官方/受控协议训练（H0） | env-dfine | `docs/phases/P0_baseline.md` P0.1–P0.8 | 评测两实现一致；公开权重差 ≤ 0.5 AP；受控基线 3 种子 |
| P1 | 不训练：真实预测上的物理细化、Δ 标定、查询中心偏差（H2、H3、H6） | env-dfine + CPU | `pre3_refine_predictions.py`、`eval.compare`，全部先在 holdout 上 | 关口 1（H3）、关口 2（H2） |
| P2 | 训练期改动：NWD 代价（H4）、物理辅助损失、几何中心精化 | env-dfine | `make_cmd.py --config configs/dome/...` | 每个组件 3 种子配对比较 |
| P3 | 推理期细化、闭环（H5）、背景鲁棒性、定位—IoU 分析、红外（H7） | env-dfine、env-irstd | `eval.evaluate` 的 `error_breakdown`、`hit_curve`、`ir_pd` | E7 背景误检不增加 |
| P4 | 移植 BUTR、全部基线、写作 | 全部环境 | `/run-baseline`，`baselines/README.md` | 论文无未登记数字 |

环境在需要时再建：env-dino（DQ-DETR，P4）、env-mmdet2（NWD-RKA、HS-FPN、CFINet，P4；CFINet 另建 env-mmdet2-cfinet）、env-irstd（P3）、env-rfdetr（P4，未写脚本：按 RF-DETR docs/learn/train/index.md 的 `pip install "rfdetr[train]"`，写脚本时登记出处）。

---

## 6. 训练与评测的标准命令（模板）

所有命令都经 `scripts/run.py` 执行；`{run_dir}`、`{out}` 由 run.py 替换。

```bash
# 训练（受控协议，默认）：基线与本方法只差 --config
python scripts/run.py --phase P2 --hypothesis H4 --seed 0 --note "controlled" -- \
  python scripts/make_cmd.py --family dome --config <配置> --dataset aitodv2 --mode train \
  --seed 0 --ngpu 4 --run-dir {run_dir} --exec

# 测试：调参阶段 --eval-split holdout；最终报告 --eval-split test（默认）
python scripts/run.py --phase P2 --hypothesis H4 --seed 0 --note "test, last.pth" -- \
  python scripts/make_cmd.py --family dome --config <配置> --dataset aitodv2 --mode test \
  --seed 0 --ckpt outputs/<训练ID>/ckpt/last.pth --run-dir {run_dir} --exec

# 统一评测
python scripts/run.py --phase P2 --hypothesis H4 --seed 0 --note "eval test" -- \
  python -m eval.evaluate --dataset aitodv2 --pred outputs/<测试ID>/predictions_test.json --out {out}

# 配对比较（每个种子一次）
python scripts/run.py --phase P2 --hypothesis H4 --seed 0 --note "compare test" -- \
  python -m eval.compare --dataset aitodv2 --pred-a <本方法预测> --pred-b <基线预测> \
  --metrics AP AP75 AP_verytiny AP_tiny AP_small --n-boot 1000 --out {out}
```

`eval.evaluate` 输出（`metrics.json`）包含：AP、AP50、AP75、每个尺寸档 AP 与 AR；`localization`（每档中心误差中位数/90 分位、对数尺度误差）；`hit_curve`（每档 IoU≥0.5…0.9 的命中率）；`error_breakdown`（正确/重复/定位错误/背景/漏检）；红外另有 `ir_pd`；以及 gt 与预测文件的 sha256。

本方法的配置文件规则：只写与官方配置的差异（`__include__` 官方配置），新组件通过 `geophys/adapters/dome_detr/` 注册。现有：`Dome-M-AITOD-nwdcost.yml`（cost_nwd=2）、`-nwdcost1.yml`、`-nwdcost4.yml`。

---

## 7. 登记论断（示例）

```yaml
- id: P2-H4-1
  statement: 受控协议，AI-TOD-v2 test，Dome-DETR-M + NWD 代价（cost_nwd=2，holdout 选定），种子 0，last.pth，AP_verytiny 相对基线之差
  hypothesis: H4
  scope: aitodv2
  evidence: outputs/<compare 的实验 ID>/metrics.json
  json_path: comparisons.AP_verytiny.delta
  value: <从 metrics.json 原样复制>
  tol: 1.0e-09
  status: supports | refutes | neutral
```
`status: supports` 只在 `ci_excludes_0: true` 且方向正确时使用；三个种子各登记一条。

---

## 8. 出错与偏离时怎么办

| 情况 | 做法 |
| --- | --- |
| 任何 verify 步骤 FAIL | 停下，修复，再跑 `/verify`；不得跳过 |
| 第三方代码与清单不符（行号漂移、文件不存在） | 不改清单去“迁就”，先确认是否拉错提交；确属清单错误时修正并在提交信息写明 |
| 复现差距 > 0.5 AP | STATUS 记录排查过程；不换种子掩盖；表中如实标注 |
| 实验退出码非 0 | 报告原文错误；修复后用新的实验 ID 重跑；旧的 outputs 不删除 |
| 假设被推翻 | `status: refutes` 登记，按阶段文档“退路”调整 |
| 官方未写明的版本、路径、参数 | 本项目做出选择，写进 STATUS（如 Q-ENV-1），不要假装是官方的 |
| 发现新的协议问题（像 F24） | 登记到 `source_audit.md`（F 编号 + 文件:行号），评估对已有结论的影响 |

---

## 9. 项目结构（由 `git ls-files` 生成，outputs/ 省略）

```
├── baselines/
│   ├── README.md          对比矩阵、两种协议、每个基线的固定流程、BUTR 重建
│   └── registry.yaml      基线登记（配置、公开数字出处、权重链接、复现状态）
├── configs/dome/          本方法的差异配置（Dome-M-AITOD-nwdcost{,1,4}.yml）
├── data/
│   ├── manifest.yaml      来源、公开数字、规范布局（含 holdout）
│   └── views.yaml         各基线要求的命名 → 规范文件
├── docs/
│   ├── GUIDE.md           本手册
│   ├── STATUS.md          当前阶段、未决问题、关口记录
│   ├── data/DATA_PROTOCOL.md
│   ├── gates/             关口报告
│   ├── phases/P0~P4       各阶段任务、命令、核对、退出条件、退路
│   └── research/
│       ├── PROTOCOL.md          假设 H0–H7、证据标准
│       ├── claims.yaml          论断台账
│       ├── related_work_log.md  文献（含发表状态与出处）
│       └── source_audit.md      源头核查 F1–F24、官方命令、数据来源
├── envs/                  env-*.sh 搭建脚本、check_env.py、locks/（实测版本）
├── eval/
│   ├── np_cocoeval.py     COCO 评测参考实现（与官方逐元素一致）
│   ├── extras.py          忽略区域、定位记录、命中率曲线、误差分解、配对自助法、红外 Pd
│   ├── evaluate.py        统一评测入口
│   └── compare.py         配对比较入口
├── experiments/
│   ├── pre1_gcm_anchor_quality.py   几何锚点质量（H3）
│   ├── pre2_pgbr_oracle.py          物理细化上界（H2）
│   ├── pre3_refine_predictions.py   对真实预测做物理细化（H2，P1 任务 4）
│   ├── p0_check_targets.py          Q1：orig_size 是否保留
│   └── registry.csv                 run.py 自动追加
├── geophys/
│   ├── core_np/{gcm,psf,metrics}.py NumPy 参考实现（已测试）
│   ├── synth.py                     合成场景
│   ├── torch_ops/{nwd,psf_render}.py（未运行）
│   └── adapters/dome_detr/{matcher_nwd,export_eval}.py（未运行）
├── scripts/
│   ├── run.py                 实验包装器（唯一的结果来源）
│   ├── check_claims.py        论断核对
│   ├── make_cmd.py            DETR 系训练/测试命令生成器
│   ├── launch_detr.py         注册本项目组件后运行 Dome-DETR / BUTR 重建版的 train.py
│   ├── train_dome_geophys.py  兼容入口
│   ├── setup_third_party.sh   拉取并锁定第三方（core / all / refs）
│   ├── verify_all.sh          12 步总核对
│   ├── verify_{manifest,third_party,data,baselines}.py
│   ├── baselines/{reconstruct_butr.sh,fetch_ckpts.py}
│   └── data/{prepare.sh,irstd_to_coco,visdrone_to_coco,merge_coco,link_images,make_holdout,
│             make_sodad_split_configs,make_views}.py
├── tests/{test_core_np,test_torch_parity,test_data,test_eval,test_launch,test_experiments}.py
├── third_party/
│   ├── pins.tsv                  15 个仓库的完整提交哈希
│   ├── extraction_manifest.yaml  可引用的第三方位置（58 项）
│   └── test_refs.tsv             测试真值仓库
├── README.md、requirements-core.txt
```
运行时生成、不进 git：`third_party/<仓库>/`（submodule 内容）、`work/`（refs、butr_rebuilt、ckpt、各仓库的可写副本）、`data/{raw,coco,work,views}/`、`outputs/**/预测与权重`。
