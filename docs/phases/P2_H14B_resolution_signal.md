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
