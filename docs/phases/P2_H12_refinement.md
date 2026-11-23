# P2（v2）H12：冻结检测器上的小框局部精修头 —— 设计（训练前提交，2026-11-23）

本文件是 H12 的**预登记设计**。在本文件提交之前没有写任何 H12 代码、没有任何 H12 结果。
任何改动只能以新提交追加并写明原因；看到 test 结果之后不得改判定标准。
v1 的 P2 任务（`P2_training.md` 中的物理辅助损失、几何中心精化）已在 v2 中放弃（PROTOCOL 第 0 节），本文件取代它们；NWD（H4）仍按 `P2_training.md` 推迟。

## 1. 为什么做、做什么

已登记的证据：
- 极小目标（< 8 px）的 AP 损失以定位为主：匹配预测换成 gt 框后 AP_vt 提高到原值的 5.6–5.95 倍（Dome-S 三种子，P1-H9-TEST-S0/S1/S2-ORBOTH-VT），公开权重 2.98–3.75 倍（P1-H9-REL-*-ORBOTH-VT）。
- 中心与尺寸必须同时修正：单项修正最多挽回 oracle_both 增益的 0.11–0.15（P1-H9-TEST-S*-ORSIZE-VT）。
- 误差在训练图像上同样存在（H10，比值 0.89，P1-H10-TRAIN-HIT75-VT）：不是泛化差距，是主检测器在这个精度上**欠拟合**；
  同一 v2 标注上完整训练的公开权重 hit@0.75_vt 达到 0.18–0.23（P1-H10-REL-*-HIT75-VT），所以 0.07 不是标注上限（推断）。
- H10 的另一个推论：检测器在训练图像上的预测误差分布与 holdout 相近，所以**用训练图像上的预测训练第二阶段**不会遇到“训练时误差太小”的分布偏移。这是本设计可行的前提，也是它与“直接多训练检测器”可能不同的地方。

问题：一个只看小框周围高分辨率像素、联合回归中心与尺寸的轻量头，能否挽回这部分定位损失，**并且比把同样的 GPU 时间用来继续训练检测器更好**，**并且确实用到了像素**（不只是学到检测器的系统偏差）？

## 2. 三个臂与判定（预登记）

对每个检测器种子 s ∈ {0, 1, 2}（Dome-S 短配方，检查点 P0-H0-20261119-214639-s0、P0-H0-20261121-000405-s1、P0-H0-20261121-094401-s2 的 best_stg2.pth）：

| 臂 | 内容 | 与谁比 |
| --- | --- | --- |
| orig | 检测器原预测（已有：P0-H0-20261120-205956-s0、P0-H0-20261121-091839-s1、P0-H0-20261121-202225-s2） | — |
| head | orig + 像素精修头（第 3 节），头的种子 = s | orig、ctrl、box |
| box | 同一个头、同样训练，但**图像输入全为 0**，只有框坐标、分数、类别 | head |
| ctrl | 检测器从 best_stg2 **继续训练**，额外 GPU 时间 ≥ head 的额外 GPU 时间（第 4 节） | head |

所有比较：`python -m eval.compare --dataset aitodv2`，按图配对 bootstrap，1000 次（若第 6 节步骤 0 实测不可行，统一改为 500 次，对 9 个比较一致适用）。

| 编号 | 推翻条件（任一成立即推翻该条） |
| --- | --- |
| H12a 有效 | 任一种子 head − orig 的 AP_vt 或 AP75 的 95% 区间含 0 或在 0 以下；或任一尺寸档（vt、tiny、small、medium）head − orig 的区间上界 < 0 |
| H12b 不是算力 | 任一种子 head − ctrl 的 AP_vt 的 95% 区间含 0 或在 0 以下 |
| H12c 用到了像素 | 任一种子 head − box 的 AP_vt 的 95% 区间含 0 或在 0 以下 |

结论只有三种写法：
- a、b、c 都不推翻 → “在 AI-TOD-v2、Dome-S 短配方上，像素精修头提高 AP_vt 与 AP75，且优于等算力续训与无像素对照”（只限这个数据集、检测器与训练量）。
- a 不推翻、b 推翻 → “增益可以由等量的继续训练得到”，H12 作为方法**被推翻**。
- a、b 不推翻、c 推翻 → “增益来自对检测器系统偏差的校准，不来自高分辨率像素”。
- a 推翻 → H12 被推翻。
每个种子都必须通过（交集检验），所以不做多重比较校正。负结果照常登记；那时论文的贡献是 H9/H10/H11 的分解与这个负结果。

描述性（不参与判定）：head 挽回的比例 = (AP_vt(head) − AP_vt(orig)) / (AP_vt(oracle_both) − AP_vt(orig))，分母用已登记的 P1-H9-TEST-S*-ORBOTH-VT。

## 3. 精修头（head 与 box 共用，唯一差别是图像输入是否置 0）

- **作用对象**：预测框边长 sqrt(w·h) < 16 px 的预测（very tiny + tiny）；其余预测不动。分数、类别、框的数量都不变（与 H9 的 oracle 一样只改框，所以 AP 变化只来自定位）。
- **输入**：以预测中心为中心、边长 S = max(16, c × sqrt(w·h)) 像素的原图窗口（越界补 0），双线性重采样到 64×64；c 为上下文倍数（调参）。
  另加标量：log w、log h（像素）、分数、类别嵌入（8 维）。
- **网络**：4 个卷积块（3×3 卷积 + BN + ReLU，通道 32/64/96/128，每块后 stride 2），全局平均池化后与标量拼接，2 层 MLP 输出 4 个数。从头训练，不用预训练权重（避免引入外部数据与依赖）。
- **输出与解码**：(dx/S, dy/S, dlog w, dlog h)；新框中心 = 旧中心 + (dx, dy)，宽高 = 旧宽高 × exp(dlog)。每个量裁剪到 [−0.5, 0.5]（防止跳到别的目标）。
- **训练目标**：检测器在 train_sub 全部 13,317 张图上的预测，与 gt 一对一贪心匹配（IoU ≥ 0.1，`experiments/diag_size_center.match`，与 H9 相同）后，作用对象中被匹配的那些；目标是对应 gt 框的 4 个残差。损失：smooth L1（β = 0.1），4 项等权。未匹配的预测不参与训练，推理时照样被头处理。
- **训练**：AdamW，权重衰减 1e-4，batch 512，余弦退火，固定 8 个 epoch（对匹配样本），混合精度；头种子决定初始化与采样顺序。
- **调参（只在 holdout、只用检测器种子 0）**：c ∈ {2, 3, 4} × 学习率 ∈ {1e-3, 3e-4}，共 6 个配置；按 holdout AP_vt 点估计选一个，并列时选较小的 c。
  box 臂用 head 选出的配置，不单独调参（它没有图像，c 对它无意义）。选定后把配置写进本文件第 8 节并提交，然后才生成 test 预测。
- holdout 只有 701 张，H8 已经显示 holdout 点估计会与 test 相反（P1-H8-TEST-S0-ORCENTER-VT）；网格因此限制在 6 个，不扩充。

## 4. 等算力对照 ctrl（核心）

- **额外 GPU 时间的计法**：head 臂相对 orig 多用的 GPU 时间 T_head = 检测器在 train_sub 上推理一次（只有 head/box 需要）+ 头的最终训练 + 头在 test 上的推理。调参网格的花费**不计入**（这偏向 head，抵消措施见第 7 节）。
  在种子 0 上实测 T_head（run_card 的起止时间），三个种子都用这个值。
- **ctrl 的轮数**：N = max(2, ceil(T_head / T_epoch) + 1)，T_epoch 为短配方每 epoch 实测时间（STATUS：约 42–45 分钟）。+1 是为了让 ctrl 的时间**不少于** head，比较对 head 更严格。
- **做法**：用 Dome-DETR 自己的续训（`-r best_stg2.pth`，`epoches = 12 + N`，其余与短配方相同：受控协议，train_sub 训练、holdout 验证，batch 4，里程碑 6/9 与 policy/stop epoch 8 都在第 12 epoch 之前，续训各 epoch 的设置与原训练最后几个 epoch 相同；学习率调度器状态随检查点恢复）。
  已在锁定提交 2dde3bc 上读代码确认（**manifest 条目待登记，见附录**）：检查点保存 model、ema、optimizer、lr_scheduler 与 last_epoch；`-r` 恢复它们并从 last_epoch + 1 继续；续训开始时先在验证集上评测起点模型作为 best 的初值；stop_epoch 之后只有验证集指标超过当前最好时才写 best_stg2.pth，且不写 last.pth。
- **ctrl 的选模**：为了与 head（按 holdout AP_vt 调参）对等，ctrl 也按 holdout **AP_vt** 在 {起点, 每个额外 epoch} 中选。Dome-DETR 在 stop_epoch 之后不保存每个 epoch 的权重，所以需要一个适配层：继承其训练器，在每个额外 epoch 后另存权重（经 `scripts/launch_detr.py`，不改 third_party）。
  若适配层不可行，退路：用 Dome-DETR 内置的 best_stg2（按其验证 AP 选），并在结论中写明“ctrl 的选模指标是总 AP，不是 AP_vt”。两者只能选一个，在开始 ctrl 之前在本文件第 8 节写明。
- ctrl 选出的若是起点本身（额外训练在 holdout 上没有提升），ctrl 的 test 预测就是 orig，照常比较。

## 5. 产出与登记

- 代码（全部未写）：`experiments/h12/`（窗口提取、数据集、网络、训练、推理写 COCO 结果文件），`scripts/make_cmd.py` 增加训练模式的 `--resume`，ctrl 的每 epoch 存档适配层。
- 测试（写代码时一起写，跑过才算数）：窗口坐标与框坐标的正反变换；残差编码/解码往返；裁剪限幅；box 臂的图像输入确实为 0；固定种子两次训练结果相同；不改 ≥ 16 px 的预测。
- 每个运行走 `scripts/run.py --phase P2 --hypothesis H12`；每个数字登记 `claims.yaml`。

## 6. 步骤（每步结束有可核对的产出；未经用户同意不开始训练）

0. **前置（不训练）**
   a. `/lit-check`：检索“对检测器输出的小框做第二阶段局部回归 / 精修”的已发表工作（检索词：tiny object box refinement second stage、small object localization refinement head、cascade refinement tiny objects），只登记打开过的页面；实质重叠时按 lit-check 流程报告用户。
   b. **评测代价**（STATUS Q-V2-1）：`np_cocoeval.accumulate` 的精度包络用的是逐个检测的 Python 循环（`eval/np_cocoeval.py:175-177`），改为等价的向量化“右侧累计最大”。要求与现实现**逐位相同**（单元测试 + holdout 实测），然后实测 test 上一次 accumulate 的时间与两份 test 评测同时在内存时的峰值内存。
      判定：1000 次的 test 比较 ≤ 6 小时则用 1000 次；否则用 500 次；峰值内存 > 55 GB 则先降内存（不改结果），否则不做比较。
   c. 把附录的 manifest 条目登记并通过 `verify_manifest.py`。
1. 检测器种子 0/1/2 在 train_sub 上的预测（`make_cmd --mode test --eval-split train_sub`，需在 make_cmd 加这个划分；只用于训练头）。holdout 预测只需种子 0（已有，P1-H2-20261121-223620-s0），因为调参只用种子 0。
2. 写 head/box 代码与测试，跑测试看到输出，提交。
3. 种子 0 holdout 调参（6 个配置），选定后写入第 8 节并提交。实测 T_head，按第 4 节算 N，写入第 8 节并提交。
4. 三个种子的 head、box 训练与 test 推理；三个种子的 ctrl 续训与 test 推理。
5. 每个 test 预测文件 `eval.evaluate` 一次（**一次只跑一个**：test 评测常驻约 28 GB，见 STATUS 2026-11-23 故障）；9 个比较（head−orig、head−ctrl、head−box，各 3 种子）。
6. 按第 2 节判定，登记，更新 STATUS 与 PROTOCOL，`/phase-gate P2`。

算力估计（**估计，不是实测**）：train_sub 推理每种子约 20 分钟（按 test 14,018 张约 22 分钟外推）；头训练每种子预算 ≤ 1 小时；ctrl 每种子 N × 约 45 分钟；test 评测每个约 40 分钟 × 9 份新预测；比较的时间取决于步骤 0b。合计约 2–3 天机器时间，比较部分可能更长。

## 7. 已知偏差与威胁

- 调参网格的花费不计入 T_head，而 ctrl 没有网格：这偏向 head。抵消措施：ctrl 的时间向上取整再 +1 epoch。结论中写明。
- 匹配阈值 IoU ≥ 0.1 宽松：一些训练目标可能是邻近的另一个目标。与 H9 的 oracle 相同的定义，不改。
- holdout 只有 701 张，调参的选择可能不稳定；test 只评一次，不回头调参。
- 结论只对 Dome-S 短配方成立；完整训练的检测器（公开权重）的欠拟合程度不同，不外推。VisDrone 上是否成立属于 H7，另行预登记。
- 精修可能把重复检测都拉到同一个 gt 上：重复检测本来就是误检，AP 影响应小；在误差分解（`error_breakdown`）中报告 duplicate 数的变化。

## 8. 提交后追加的选择（按时间顺序，只追加）

（空）

## 附录：需要登记的 manifest 条目（已在锁定提交 2dde3bc 上 Read 确认行号，**尚未写入** `third_party/extraction_manifest.yaml`）

| id | 文件:行 | 锚点 | 用途 |
| --- | --- | --- | --- |
| dome.solver.state_dict | src/solver/_solver.py:194 | `def state_dict(self):` | 检查点保存全部带 state_dict 的属性与 last_epoch |
| dome.solver.load_state_dict | src/solver/_solver.py:209 | `def load_state_dict(self, state):` | `-r` 恢复 last_epoch 与各状态 |
| dome.solver.resume_initial_eval | src/solver/det_solver.py:45 | `if self.last_epoch > 0:` | 续训开始时评测起点模型 |
| dome.solver.start_epoch | src/solver/det_solver.py:63 | `start_epoch = self.last_epoch + 1` | 续训轮数 = epoches − 12 |
| dome.solver.save_best_stg2 | src/solver/det_solver.py:146 | `self.state_dict(), self.output_dir / "best_stg2.pth"` | stop_epoch 之后只在提升时写 best_stg2 |
| dome.train.resume_arg | train.py:75 | `parser.add_argument("-r", "--resume", ...` | 续训参数 |
