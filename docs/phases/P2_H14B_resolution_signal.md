# P2-H14B: 极小目标的"每边整数决定"信号是否可从像素中取出（analysis, pre-registered 2026-11-30）

**本节在任何 test 评测、任何 H14-B 分类器训练之前写入。** 续 H14-A（oracle 整数网格地板）与 ReDHF（NeurIPS 2026, arXiv 2611.07994）的对照：H14-A 显示 Dome-L 的 AP_vt 存在 0.200 → 0.367 的理论地板（+0.167 可得），ReDHF 把同一基线推到 0.208（**仅关闭 ~7%**）。H14-B 问：剩下的 ~90% 为什么拿不到？信号是(a) 不在像素中，(b) 在像素中但在 AI-TOD 噪声水平之下，还是 (c) 在像素中但被下采样破坏？

本文件是诊断分析的预登记，不是方法。所有判定按"CI 是否含 0"给出，不写"推翻 / 支持"之外的陈述。

## 1 诊断问题（不是假设）

对于 AI-TOD-v2 整数像素标注的 <16 px 边框：

- **B1（存在性，在噪声无关的条件下）**：当预测框的边距真值 <1 px 时，每边 `floor / ceil / keep` 三分类的信号是否存在于"原图像素"中？用合成正控（干净 PSF 图像、连续真值、整数标注）决定。若此题失败，H14-B 终止，不做实数据。
- **B2（噪声水平的作用）**：把 B1 的合成图像加等于 AI-TOD-v2 <16 px 框经验 SNR 的高斯噪声，信号是否仍然可取出？
- **B3（真实数据）**：在 AI-TOD-v2 上，分类器在以下输入下与"无图像对照"相比胜出吗？输入：(i) 原图像素窗口（native 分辨率，H14-LAT 的做法但目标受控）、(ii) 冻结骨干的 stride-4 高分辨率特征窗口（ReDHF 的 P1 层级）、(iii) 两者拼接。
- **B4（与 ReDHF 的对账）**：若 B3 的 (ii) 显示信号在 stride-4 特征中可取出，H14-B 的分类头是否能把 oracle 地板关闭比 ReDHF 的 +0.012 APvt 更多？（上限估算：把分类器输出的每边决定按 `lattice_decode` 的方式套用并 `eval.evaluate` 一次。test 只跑一次。）

ReDHF 本身不复现，不构成 H14-B 的证据；它只用于定位我们的分析在 ReDHF 的已报告结果的哪个位置。

## 2 分类器与统一训练协议

- **模型**：复用 `experiments/quant/lattice.py` 的 RefineNet（arm=head 像素，arm=feat stride-4 冻结特征，arm=box 无图像对照），**只改目标**为预测与真值在范围内（|p−g|<1 px）时的 floor/ceil/keep 三分类；对不在范围内的边跳过。四条边分别评估，不再平均。
- **窗口**：H12/H14 几何 `window_grid`，窗口 = 2× 框尺寸，`OUT=64` 采样点。
- **优化**：8 epoch、AdamW、lr=1e-3、weight_decay=H12 常数、AMP。batch 组成同 H12。
- **种子**：3 种子（0、1、2）；每个种子独立训练并各自报告准确率。
- **不允许**：改第三方代码；把目标扩到 |p−g|≥1 的边；在 test 上选任何超参。

### 2.1 合成生成器（B1、B2）

- 复用 `geophys/core_np/psf.py` 与 `geophys/core_np/gcm.py`：高斯 PSF 渲染点源，继承本项目既有工具。
- 每张合成图 800×800 px、源数 ~250（与 AI-TOD-v2 单图平均 ~250 实例可比，估算，未复核）、每源继续带连续中心 `(cx_cont, cy_cont)` 与连续宽高 `(w_cont, h_cont)`；标注 box 对 `cx/cy ± w/2, h/2` 做 `round` 后写成整数四角 → xyxy。亮度从 AI-TOD-v2 小目标像素强度经验分布采样（在 step 3.1 中测量）。
- "预测"从标注 box 通过 **已知可控的高斯扰动**生成：`σ = 0.5 px` 的中心扰动 + `σ = 0.3 px` 的边扰动；只保留 |p−g|<1 的边。这样 B1 的分类器面对的是 H14-A 相同范围的问题，但真值无噪。
- **B2 噪声匹配**：测量 AI-TOD-v2 <16 px 框 crop 的经验噪声 σ（见 step 3.1），生成 `σ_match` 的合成；也跑 `σ_match × 0.5`（低噪）、`σ_match × 2`（高噪）三档。

### 2.2 真实数据（B3）

- 样本：复用 `experiments/h12` 的 `build_samples`，只保留 |p−g|<1 的边；按边数（不是框数）大致平衡 floor/ceil/keep（具体平衡策略：对每边 class，保留等量样本到较少类的 1.5 倍，具体数字在 step 4 测出后写死）。
- 训练/评估集：train_sub 种子 0 样本（P2-H12-20261123-162102-s0）训练，holdout 调超参与早停，test **只跑一次**。

## 3 预先登记的量和判定规则

### 3.1 事前测量（不是判定）

| id | 说明 | 预期区间（仅用于 sanity） |
|---|---|---|
| H14B-DATA-SNR-VT | AI-TOD-v2 train <8 px 框 crop 的像素 SNR（框内强度 95% 分位 − 框边缘背景中位数） / 框周 2 px 环背景 MAD | 未知；用于 step 2.1 校准 |
| H14B-DATA-N-BOXES-SMALL-INRANGE | train_sub 种子 0 中 |p−g|<1 的边数（<16 px 框） | ≥ 50k（保证分类器有样本） |
| H14B-DATA-MAJ-PER-EDGE | 多数类 per edge 的 holdout 准确率（无图像对照） | 0.33 – 0.55（H14-LAT 测过 ~0.535） |

### 3.2 决策量（全部都按 3 种子平均 + 配对 bootstrap 95% CI 相对于 box 无图像对照）

| id | 条件 | 判定规则 |
|---|---|---|
| **B1-SYNTH-CLEAN-DELTA** | 干净合成，arm=head − arm=box，holdout 准确率差 | CI 下界 > 0 **必要条件**；若 ≤ 0，B1 失败：**H14-B 终止**（分类器设计有问题，H14-LAT 的 0.013 lift 也不可信）|
| **B2-SYNTH-NOISY-DELTA** | σ_match 噪声合成，arm=head − arm=box | **只报告**。若 CI 下界 > 0：信号在 AI-TOD 水平噪声下仍可取；若 ≤ 0：信号被该噪声水平淹没 |
| **B3-REAL-HEAD-DELTA** | AI-TOD-v2 真实，arm=head − arm=box（holdout） | **只报告**。CI 下界 > 0 = 像素里有可取出的信号 |
| **B3-REAL-FEAT-DELTA** | 同上，arm=feat（stride-4 冻结特征） | 同上。CI 下界 > 0 = 特征里有可取出的信号 |
| **B3-REAL-COMB-DELTA** | 同上，arm=head+feat 拼接 | 同上 |
| **B3-REAL-\*-TEST-\*** | 上三者在 **test** 上一次评测（不重新选超参） | 同 B3 holdout 的判定规则；test 结果与 holdout 符号不一致须在报告中标注 |
| **B4-AP-DELTA** | 若 B3 任一臂 holdout CI 下界 > 0 且相对 box 差 ≥ 0.005 准确率，按 `lattice_decode` 把其决定套到 CEIL 预测上，`eval.evaluate` 一次，报告 ΔAP、ΔAP_vt 与 CI | 对账性指标；写明相对 ReDHF 的 +0.012 APvt 的位置 |

### 3.3 对账陈述

H14-B 最终报告须给出以下陈述之一（按实际结果），每个都有明确的证据条件：

- **「信号不在像素中」**：B1 失败 ∨ (B1 通过 ∧ B2 失败 ∧ B3-REAL-HEAD CI 下界 ≤ 0)
- **「信号在像素中但被 AI-TOD 噪声水平淹没」**：B1 通过 ∧ B2 失败 ∧ B3-REAL-HEAD CI 含 0
- **「信号在原图像素中、在骨干特征中被下采样破坏」**：B3-REAL-HEAD CI 下界 > 0 ∧ B3-REAL-FEAT CI 含 0
- **「信号在原图像素与骨干特征中都可取出」**：B3-REAL-HEAD CI 下界 > 0 ∧ B3-REAL-FEAT CI 下界 > 0 — 此时 B4 决定是否构成方法路线

无论哪一种，都是 dataset-level 的 AP 上界 + 当前架构距离上界多远的量化陈述；都给 ReDHF 的架构贡献定位到具体的位置。

## 4 鲁棒性侧写（在主评测之后）

- **H14-A 噪声复测**：按 TOLF（arXiv 2601.00617）的提示，H14-A 的 oracle 地板用"双种子检测器一致为非背景"的框子集重算一次，CI 不含 0 仍成立 → H14-A 不是在拟合标注噪声；若 CI 含 0 → 必须撤回 H14-A 的一部分。该子集定义在运行前写死，不许在看到结果后改。

## 5 预先排除的操作

- 不在 test 上选任何超参；holdout 上选 lr/epochs/early stopping/批次组成的一个固定配置后，test 评一次。
- 不修改第三方代码；不改 lattice_export / lattice_decode / rounding_acc。
- 不改 B1/B2/B3/B4 的判定规则（CI 下界 vs 0），直到数据到齐再讨论。
- 不以 B4 的点估计 AP 做 ReDHF 的"胜/负"宣告；B4 只有预登记的 ΔAP 与 CI，ReDHF 本身不复现。
- 若 B1 失败：不做 B2/B3/B4，直接写"工具层面负结果"，H14-B 终止；不改分类器设计后重跑。

## 6 阶段顺序与停止条件（go/no-go 门）

1. **step 0**：事前测量（3.1）和平衡策略写死。清洁 tree 提交。
2. **step 1 — B1 门**：干净合成正控；若 B1 通过，继续；若 B1 失败，结束阶段，写"工具层面负结果"。
3. **step 2**：B2 噪声匹配（3 档）；只报告。
4. **step 3**：B3 holdout（3 臂 × 3 种子）；按 holdout 选早停 epoch（在运行前写死规则："loss 在验证集上 2 epoch 不降则停"，不是基于 B3 准确率）。
5. **step 4**：B3 test（3 臂 × 3 种子），一次评测。
6. **step 5**：B4 AP 对账（若 B3 任一臂通过门），一次评测。
7. **step 6**：4 的鲁棒性侧写；登记所有 claims；更新 STATUS/PROTOCOL。

## 7 完成标准

- 所有数字进入 `claims.yaml`，`check_claims.py` 通过。
- STATUS、PROTOCOL 的 H14 行更新为含 H14-B 的对账陈述。
- `related_work_log.md` 已登记 ReDHF、TOLF 的最终阅读结果。
- memory 中保存本预登记对应的讨论回复（按用户规则）。

## 8 退路

- B1 失败 → "工具层面负结果"，H14-A 的论证不变，H14-B 不是独立贡献。
- B3 所有臂 CI 含 0 且 B1 通过 + B2 失败 → **"数据噪声假说"**：这是 H14-B 的主要贡献形态，不是失败。
- B3 任一臂 CI 下界 > 0 → 可能开启 H14-C 方法路线；是否做由用户决定。

## 9 增补（2026-11-30，**探索，非预登记**；在看到 B3 head 臂 holdout 结果之后写入）

**动机（如实记录）**：B3 head 臂三个种子的 holdout 准确率 0.529 / 0.528 / 0.529，与 box 对照 0.528 相同，训练损失停在 0.690（ln 2 = 0.693）。B2 只匹配了**图像噪声**；合成数据里整数标注始终是 round(真实边)，即 |标注 − 真实边| ≤ 0.5 px。若真实标注者的误差大于此，标注就不再跟随图像，任何分类器都学不到。B2 区分不了"真实图像缺少亚像素内容"与"标注噪声超过亚像素尺度"。本增补测后者能否单独复现 B3 的结果。

**设计**：与 B2 相同（σ=40 噪声匹配图像，400 张训练 / 100 张验证，PSF σ=1.0，预测 = 标注 + 同样的中心/边扰动），只改一个变量：标注前每条边加 N(0, σ_l) 的标注误差再取整（`h14b_synth --label-jitter σ_l`；σ_l=0 时与 B2 逐位相同，已核对）。σ_l ∈ {0.25, 0.5, 0.75, 1.0} px；head 与 box 各 3 个种子；按图像配对 bootstrap（n_boot=500，seed 0）。

**报告（只描述，不判定）**：
- head − box 准确率差与 CI 随 σ_l 的曲线；
- CI 首次含 0 的 σ_l；
- head 准确率与 B3 真实 head 准确率相同时的 σ_l（相邻两档线性插值），记为"等效标注噪声"。

**作用域与限制**：结论只能写"在合成数据上"。"等效标注噪声"只说明"σ_l 量级的标注误差**足以**复现 B3 结果"，不证明 AI-TOD 的标注误差就是这个值。图像侧差异（真实图像的重采样、JPEG 压缩、PSF 宽度）没有匹配，同样可能贡献。不用于 test，不改变 B1–B4 的预登记判定规则。

## 10 增补（2026-11-30，**探索，非预登记**；在看到 §9 标注噪声扫描结果之后、运行之前写入）

**为什么改方向（如实记录）**：§9 的扫描在 σ_l = 1 px 时 head − box 仍约 +0.12（P2-H14B-JIT-1P0-*），按 2026-11-30 写下的决策表第 3 行本应转向"图像侧退化"合成实验。但 §9 的设计有缺陷：合成预测 = 标注 + 与图像无关的扰动，而真实检测器的残差是用过图像之后剩下的部分，所以 §9 无论 σ_l 多大都复现不了 B3 的零差，**它既不支持也不否定"标注噪声"解释**。在投入图像退化实验之前，先在**真实图像**上做正控，代价更低、更直接。

**设计**：与 B3 完全相同（AI-TOD-v2 train_sub 种子 0 样本训练、holdout 评估、RefineNet 8 epoch、lr 1e-3、head 与 box 各 3 个种子），只改一处：每个预测框中心加已知随机位移 (dx, dy) ~ N(0, 0.5) px，宽高不变（`h14b_train --perturb-center 0.5`，训练用 perturb seed 100，验证用 101，各臂相同）。目标仍是位移后的预测与整数标注的每边 floor/ceil，|p′−g|<1。宽高不变，所以 box 臂看不到位移。

**判定（只此一条，运行前写死）**：按图像配对 bootstrap（n_boot=500，seed 0，只计 gt < 16 px），head − box 差的 95% CI：
- 3 个种子下界都 > 0 → 真实 AI-TOD 图像**含有**分类器能读出的亚像素位置信息；B3 的零差解释为"检测器已用尽图像信息，剩余残差不在图像中"（与标注噪声相容，但本实验不单独证明标注噪声）。
- 任一种子 CI 含 0 → 真实图像连 ±0.5 px 的已知位移都读不出；转向决策表第 3 行（图像侧退化合成实验）。

**作用域**：holdout，探索；不用于 test；不改变 B1–B4 预登记判定。

## 11 增补（2026-11-30，**流程健全性检查，非假设检验**；在看到 §10 结果之后、运行之前写入）

**原因**：§10 正控三个种子 CI 都含 0（P2-H14B-PC-*），按 §10 规则应转向"图像侧退化"。但 B3 head、§10 head 都等于 box，若 head 臂在真实图像上的数据通路本身有误（例如窗口取错图或坐标错），这两个零结果都无效。H14-LAT 曾在真实数据上用同一通路得到 +0.013（目标不同），只是旁证。

**设计**：目标改为**与标注无关**的"已知注入位移的方向"（`h14b_train --target shift-sign`：x 边 = dx>0，y 边 = dy>0，全部边计入），中心位移 N(0, σ) px、宽高不变，box 臂看不到。
- σ = 2 px，head 与 box 各种子 0：**通路检查**。判定：head 准确率 ≥ 0.70 且 head−box CI 下界 > 0 → 通路正常；否则通路有误，B3 head 与 §10 结论全部作废，先修通路。
- σ = 0.5 px，head 与 box 各 3 个种子：**不依赖标注的亚像素可见性**。判定：3 个种子 head−box CI 下界都 > 0 → 真实图像能显示已知 0.5 px 位移；§10 的失败则归因于目标里的标注（g 与真实位置的偏差），不是图像。任一种子 CI 含 0 → 真实图像读不出 0.5 px 位移（图像侧），§10 结论成立。

**限制**：可观测量是 (p+d) − c，其中检测器自身误差 p − c 未知且混在里面；因此 σ=0.5 的结果是"在本检测器预测附近"的可见性，不是绝对的图像分辨率。holdout，探索，不用于 test。

## 12 增补（2026-12-01，**探索，非预登记**；在 §11 之后、在本节任何登记运行之前写入）——Q-V2-4 成因

**探索发现（草稿脚本，未登记，只用于提出本节的检验）**：
- AI-TOD-v2 中来自 xView、VisDrone 的框宽、高约 93–97% 为偶数；DOTA、DIOR、Airbus-Ship 约 50%。AI-TOD v1（`aitod_trainval_v1_1.0.json`）中 xView、VisDrone 为 100% 偶数。
- VisDrone 原始标注（`raw/visdrone`）与 AI-TOD-v2 对照：左/上边不变，源宽（高）为奇数时宽（高）恰好少 1。
- 代码来源（只读克隆，未运行）：AI-TOD@7f56cb6 `aitodtoolkit/generate_aitod_imgs.py:210,243` 对 xView 框做 `wwtool.xyxy2cxcywh` → 平移 → `wwtool.cxcywh2xyxy`；wwtool@efa3526（2019-12-23）`wwtool/transforms/bbox.py` 中为 `cx=(xmin+xmax)//2`、`xmin=cx-w//2`、`xmax=cx+w//2`。整数输入下 xmin 不变、w 为奇数时 xmax 少 1。wwtool 后续版本（≥08d055d）改为 `int(cx±w/2.0)`，不产生此现象。AI-TOD 构建时使用的 wwtool 版本未写明（**未确认**）。

**机制假设**：xView、VisDrone 的右/下边在源尺寸为奇数时被确定性地内移 1 px，这一移位取决于源标注宽高的奇偶，与图像中的亚像素位置无关；它会使这些边的 floor/ceil 目标对图像不可预测。左/上边，以及 DOTA/DIOR/Airbus 的全部边不受影响（"clean" 边；`experiments/quant/h14c_provenance.py: edge_keep_mask`）。

**C1 机制复现（确定性）**：`python -m experiments.quant.h14c_provenance`，用 efa3526 往返变换处理 VisDrone 原始框（去掉类别 0、11，与 wwtool `visdrone_parse` 相同），统计与 AI-TOD v1、v2 VisDrone 框的精确一致率（按尺寸档），并给出各来源宽高奇偶表。判定：v1 trainval 与 test 的往返一致率都 ≥ 0.95 且高于"只平移"一致率 → VisDrone 部分的机制成立。xView 原始标注不在本机，只能写"与奇偶数据一致"。

**C2 分层重评（不重训）**：用 B3 holdout 已有的 head、box 预测（种子 0–2），`h14b_compare --max-side 16 --edge-subset {clean, touched, nonlattice}`。只作描述，不作判定（分类器在含被移位边的目标上训练）。

**C3 决定性检验**：head 与 box 用 `--edge-subset clean` 在 train_sub 上重训（其余参数与 B3 相同），种子 0–2，在 holdout clean 边（gt < 16 px）上配对 bootstrap。判定：
- 3 个种子 head−box CI 下界都 > 0 → 被移位的边掩盖了可读信号：工具链移位是 B3 零结果的成因之一，clean 边的标注随图像变化。
- 任一种子 CI 含 0 → clean 边的标注同样不随图像的亚像素位置变化；工具链移位真实存在但**不足以**解释 B3，剩余成因（标注者整数精度等）本数据无法再分离。
次要（描述）：C3 分类器在 `nonlattice` 子集上的 head−box。

**限制**：holdout、单一检测器（Dome-S 种子 0 的预测）；不用于 test。

## 13 增补（2026-12-01，**预登记，在本节任何运行前写入**）——补做 P2 关口的三项缺口

**背景（如实记录）**：P2 第二次关口（docs/gates/P2.md 第二次报告）判定未通过，缺口三项：(1) comb 臂（head+feat 拼接）未实现、未运行；(2) `h14b_train` 没有早停，9 个 B3 holdout 固定跑 8 epoch（偏离 §6 step 3）；(3) §4 鲁棒性侧写未运行，子集定义未写死。本节把三项的实现与判定规则在运行前全部写死。

### 13.1 comb 臂（head+feat 拼接）

**实现**：`Refiner(arm="comb", c, n_cls)` 的窗口同时含 head（原图 3 通道 64×64）与 feat（骨干 4 层各经 1×1 降维到 64 通道的 64×64），沿通道维拼接 (3 + 256 = 259 ch)。网络其余部分（卷积块 32/64/96/128、GAP、MLP）与 head/feat 共用（`experiments.h12.model.RefineNet`，只把 `in_ch` 改为 259）。前向需要骨干，和 feat 臂一样接 `--backbone-ckpt`。

**数据流**：AI-TOD 全部 800×800，`load_image_dome` 的 resize 为恒等；comb 用 `MODE="dome"` 的张量既作 head 窗口源（to_float 后直接采样），也作骨干输入。非 800×800 输入直接报错（AI-TOD 以外不用 comb）。

**单元测试**：(a) 可训练参数量 = head 参数量 + feat 降维 4 层参数量；(b) 固定种子 2 次训练逐位相同（CPU）；(c) 800×800 输入下，comb 窗口前 3 通道 = head 窗口，后 256 通道 = feat 窗口（比较）；(d) 非 800×800 输入报错。

**运行**：AI-TOD-v2 train_sub 种子 0 样本训练、holdout 评估，`--epochs 8`、`lr 1e-3`、`c 2`、3 个种子（0/1/2），同 B3 其它臂。运行前写死的判定规则：comb − box 差的按图像配对 bootstrap 95% CI（n_boot=500，seed=0；只计 gt<16 px、|p−g|<1 的边）：
- 3 个种子下界都 > 0 且相对 box 差 ≥ 0.005 → "信号在 head+feat 的联合特征中可取出"（新增 §3.3 第 5 行）。若此行成立，B4 以同一规则判定；
- 任一种子 CI 含 0 → comb 不比 box 可靠更好，与 head、feat 的 holdout 结果一致。

### 13.2 早停（val loss 2 epoch 不降则停）

**实现**：`h14b_train` 每个 epoch 结束后在 val_samples 上一次 forward，计算 cross-entropy（与训练同样的 ignore_index=-100、同样的 in-range 掩码），记入 `val_ce_per_epoch`。规则：从 epoch 2 起，若 `val_ce[ep] > min(val_ce[:ep])` 且 `val_ce[ep-1] > min(val_ce[:ep-1])` → 停止；保存**最小 val_ce** 的权重用于预测（tiebreak：取更早的 epoch）。`--epochs` 仍为上限。`stopped_at_epoch` 与 `best_epoch` 写入 metrics.json。固定预算 8 epoch；comb 与原 3 臂同。

**单元测试**：(a) 全程 val_ce 单调下降 → 不触发早停，跑满 epochs；(b) 故意构造一个人为 val_ce 序列 [0.5, 0.4, 0.3, 0.35, 0.4, 0.28, ...] 使早停规则第 5 个 epoch 触发（epoch 3、4 都比 min=0.3 高），函数返回 best_epoch=2；(c) 加载 best weights 的 predict 与保存时 argmax 的 predict 等价。

**运行**：**重新运行**全部 B3 holdout（box、head、feat 各 3 种子，共 9 个），加 comb 3 种子，共 12 个 run；注册为 `P2-H14B-B3-ES-*` 系列（ES = early-stop），与既有 `P2-H14B-B3-HO-*`（固定 8 epoch）**并存**，不覆盖。原 `B3-HO-*` 作为"偏离预登记"的历史记录保留。P2 第三次关口使用 `B3-ES-*`。

**判定规则（运行前写死，对 B3-ES-* 使用）**：与原 §3.2 同——head−box、feat−box、comb−box 的 3 种子 CI 下界都 > 0 且差 ≥ 0.005 → 该臂"信号在像素/特征/联合中可取出"；任一 CI 含 0 → 零结果。

### 13.3 §4 鲁棒性侧写（H14-A 在双种子一致子集上复测）

**动机**：按 §4 与 TOLF（34.2% 噪声）提示，检验 H14-A 的 oracle 地板是否在"两个独立训练种子都认为非背景"的框子集上仍成立。

**子集定义（运行前写死）**：对 AI-TOD-v2 test 的每个 GT 框 g，保留 g 当且仅当 OURS-S0（P2-H14A-OURS-S0）与 OURS-S1（P2-H14A-OURS-S1）的 CEIL 预测里**都**存在 ≥1 个预测 p 满足 **IoU(p, g) ≥ 0.5 且 p.score ≥ 0.3**。这两个阈值与 `eval.evaluate` 默认报告的 AP50 门槛与 Dome-DETR 官方后处理的分数门槛同数量级，运行前写死，不许改。filter 脚本：`experiments/quant/consensus_subset.py`（新增），输入两个预测 json、GT json，输出过滤后的 GT json 与被保留/被丢弃框数的摘要。单元测试：(a) 完全重叠时所有框保留；(b) 两组预测无重叠时全部丢弃；(c) 单边重叠也丢弃；(d) 过滤后 json 的 image_id、category_id 一一对应原输入。

**运行**：
- 6 个臂（OURS-S0/S1/S2、DOMES、DOMEM、DOMEL）× 2 个解码（CEIL、ORACLE-PE）× 过滤后 GT = 12 次 `eval.evaluate`。为节省时间，仅重评留下的 image_id 子集（过滤后 GT 为空的 image 整个移除）；每次 run.py 产出一个新 run_dir。
- 6 次 `eval.compare` paired bootstrap（ORACLE-PE − CEIL，n_boot=500，seed=0），同原 §2。

**运行前写死的判定规则**：对 AP_vt（very tiny）：
- 6 个臂的 CI 下界都 > 0 → H14-A 鲁棒（§4 原条件）。
- 6 个臂中 ≥ 1 个 CI 含 0 → "部分撤回"，在 PROTOCOL 中标注哪个臂上标注噪声压缩了 oracle 地板；原 H14-A 数字不删除。
- 全部 CI 含 0 → 完全撤回 H14-A 的 AP_vt 地板主张；保留 AP、AP75 的地板是否成立再按同规则审视。

**限制**：子集定义依赖我们的 Dome-S 短配方检测器（12 epoch），这本身就是"弱检测器"；若其漏检高尺寸档的真实框，可能过度收缩子集。但：原 H14-A 的地板是**AP_vt 的差**，其对分母（GT 数）不敏感，因此过度收缩不会人工创造地板。

### 13.4 执行事故记录与重复运行的取舍（2026-12-02，**在查看任何 B3-ES 准确率之前写入**）

**事故**：§13.2 的 B3-ES 链第一次启动时命令末尾带了 `&`，工具报告“已结束”，实际子进程仍在运行；随后重新启动同一条链（并删除了状态文件），**两条相同的链并发运行**。后果：(1) box、head 的每个 (臂, 种子) 各有两个运行目录（相隔约 1 分钟，同一命令同一种子）；(2) 两个 feat 种子 0 运行同时占用 GPU 与磁盘（`P2-H14-20261201-165330-s0`、`-165331-s0`），两者都**没有完成**（无 run_card.json、无 metrics.json），本机随后死机并被强制关机。这两个未完成目录按规则保留，不删除、不登记为结果。

**取舍规则（运行前写死，不依据结果）**：每个 (臂, 种子) 取**先开始**的那个运行登记为 B3-ES-*；另一个作为**重复运行**登记为 `B3-ES-REP-*`，只用于报告“同命令同种子两次运行的准确率差”（CUDA 非逐位可复现，见 §8 第 8 条的同类说明）。重复运行不参与任何判定。

**今后的执行规则**：任何后台链启动后，先核对进程列表中只有一个对应 python 进程，再继续；不再在命令末尾使用 `&`。feat、comb 臂逐个运行（一次只跑一个），每个结束后检查 metrics.json 再启动下一个。

**GPU 显存（2026-12-02，同日追加）**：单个 feat 运行（无任何重复）就占满 24 GB 显卡中的约 23.4 GB（`nvidia-smi`，停止该进程后回落到 0.76 GB），Windows 桌面与训练争用同一张卡，存在使系统停顿的风险；该运行在第一个 epoch 之前被我手动停止（`P2-H14-20261202-132357-s0`，无 metrics，保留，不登记）。处理：`h14b_train` 增加 `--gpu-mem-fraction`（`torch.cuda.set_per_process_memory_fraction`），feat、comb 运行一律 `--gpu-mem-fraction 0.6`（约 14.4 GB，留约 10 GB 给桌面）。它只限制分配器缓存、不改计算；若真实需求超出则 OOM 报错而不是拖垮系统。核对：真实 GPU 上 3 GB 分配成功、20 GB 请求抛 `OutOfMemoryError`。首次写的版本对不带索引的 `torch.device("cuda")` 会崩溃，已在真机核对时发现并修复（`device.index` 为空时取 `torch.cuda.current_device()`）。

**comb 的显存上限（2026-12-02，同日追加）**：feat 三个种子在 `--gpu-mem-fraction 0.6` 下正常完成。comb 种子 0（`P2-H14-20261202-140447-s0`）在上限内 OOM（20 秒，第一个 epoch 内；日志：需分配 3.89 GiB，已分配 6.14 GiB，另有 5.23 GiB 已保留但碎片化，上限 14.40 GiB）。原因：comb 的窗口输入由 head 窗口与 256 通道 feat 窗口 `torch.cat` 得到，比 feat 多一份完整窗口张量副本，框数很多的图像上峰值更高。该失败目录保留，不登记为结果。处理：comb 的三个种子改用 `--gpu-mem-fraction 0.75`（约 18 GB，桌面仍有约 6 GB）；不改计算、不改批大小、不改任何超参，所以与其它三个臂可比。

### 13.5 comb 对非 800×800 图像的处理（2026-12-02，**修改 §13.1 的“非 800×800 直接报错”；在任何 comb 结果之前写入**）

**发现**：§13.1 假设 AI-TOD 图像全为 800×800 并让 comb 对其它尺寸报错。实际：train_sub 13317 张中 3 张不是（800×788、800×799、800×801；共 63 个框，占训练框 0.018%，全部 <16 px），holdout 701 张与 test 14018 张中被 B3 使用的 holdout 无一例外（test 有 4 张、23 个框，B3-ES 不使用 test）。`P2-H14-20261202-140548-s0` 因此在训练中途报错（保留，不登记）。
**处理**：comb 的 head 部分改用 Dome 预处理后的 800×800 张量（骨干看到的同一张图），两部分窗口都在 `坐标 × scale`（scale = 800/W, 800/H，与 feat 臂相同）上采样；800×800 图像上 scale=1，窗口与 head 臂逐位相同（测试 `test_comb_windows_match_head_and_feat_concat_on_800x800`）。训练集与其它三个臂完全相同，不剔除任何图像。代价：这 3 张图上 comb 的“像素”部分经过了 ≤2% 的重采样，影响 63 个训练框；评估集（holdout）无影响。

### 13.6 comb 的前向实现：不物化拼接张量（2026-12-02，**在任何 comb 结果之前写入**）

**发现**：comb 在 `--gpu-mem-fraction 0.6` 与 `0.75` 下各 OOM 一次（`P2-H14-20261202-140447-s0`、`-140849-s0`，均保留、不登记）。后者：已分配 7.88 GiB、保留未用 8.20 GiB（碎片）、需连续分配 5.04 GiB，上限 18 GiB。继续抬高上限会把桌面的显存挤到 3.5 GB 以下，不可取。
**处理（数学等价，不改参数、超参、批大小、训练集）**：`RefineNet` 的第一层 3×3 卷积作用在 `cat([w_head(3 通道), w_feat(256 通道)])` 上；改为对两组通道分别卷积后相加，权重沿输入通道切分（`conv(cat[a,b]) = conv_a(a) + conv_b(b)`），所以 259 通道的拼接张量（及其半精度副本、反向时的梯度副本）不再生成。参数张量形状不变（n_params 测试仍成立），checkpoint 与拼接版互通。批内跨图像的拼接按通道组分别进行。
**核对**：`test_comb_split_conv_equals_concatenated_conv`：同一组参数下，分组输入与拼接输入的输出与第一层权重梯度一致（rtol 1e-4 / 1e-3）。数值上与拼接版只差浮点加法顺序（AMP 下为半精度累加的舍入差），不是逐位相同；因此 comb 的结果只能与其它臂做“同配方”比较，不声称与假想的拼接版逐位一致。
