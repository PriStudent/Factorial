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

问题：一个只看小框周围高分辨率像素、联合回归中心与尺寸的轻量头，能否挽回这部分定位损失，**并且比把同样的 GPU 时间用来继续训练检测器更好**，**并且确实用到了像素**（不只是学到检测器的系统偏差），
**并且比在冻结检测器的特征上做同样的精修更好**？

**修订 1（2026-11-23，lit-check 之后、任何 H12 代码之前；用户选择“差异化”）**：RefineBox（arXiv 2307.11828，会议未确认，related_work_log 2026-11-23）已经做了
“冻结 DETR + 轻量框精修网络”，输入是检测器骨干特征上的 ROI Align。所以“冻结检测器 + 精修头”本身不是新意。H12 的新问题改为：
**对极小目标，原图像素是否携带检测器特征已经丢失的定位信息？** 机制上的理由：Dome-S 的最细特征层步长为 4（`configs/dome/Dome-S-AITOD.yml` 的 feat_strides，
输入 800×800，AI-TOD 图像本身为 800×800），< 8 px 的目标在最细层上不到 2×2 个格子。为此增加第 5 个臂 feat 与判定 (d)。

## 2. 三个臂与判定（预登记）

对每个检测器种子 s ∈ {0, 1, 2}（Dome-S 短配方，检查点 P0-H0-20261119-214639-s0、P0-H0-20261121-000405-s1、P0-H0-20261121-094401-s2 的 best_stg2.pth）：

| 臂 | 内容 | 与谁比 |
| --- | --- | --- |
| orig | 检测器原预测（已有：P0-H0-20261120-205956-s0、P0-H0-20261121-091839-s1、P0-H0-20261121-202225-s2） | — |
| head | orig + 像素精修头（第 3 节），头的种子 = s | orig、ctrl、box |
| box | 同一个头、同样训练，但**图像输入全为 0**，只有框坐标、分数、类别 | head |
| feat | 同一个头、同样训练，但窗口里放的是**冻结检测器的骨干特征**（ROI Align，第 3 节），不是像素 = RefineBox 式的特征精修（不是 RefineBox 的复现） | head |
| ctrl | 检测器从 best_stg2 **继续训练**，额外 GPU 时间 ≥ head 的额外 GPU 时间（第 4 节） | head |

所有比较：`python -m eval.compare --dataset aitodv2`，按图配对 bootstrap，1000 次（若第 6 节步骤 0 实测不可行，统一改为 500 次，对 9 个比较一致适用）。

| 编号 | 推翻条件（任一成立即推翻该条） |
| --- | --- |
| H12a 有效 | 任一种子 head − orig 的 AP_vt 或 AP75 的 95% 区间含 0 或在 0 以下；或任一尺寸档（vt、tiny、small、medium）head − orig 的区间上界 < 0 |
| H12b 不是算力 | 任一种子 head − ctrl 的 AP_vt 的 95% 区间含 0 或在 0 以下 |
| H12c 用到了像素 | 任一种子 head − box 的 AP_vt 的 95% 区间含 0 或在 0 以下 |
| H12d 像素优于特征 | 任一种子 head − feat 的 AP_vt 的 95% 区间含 0 或在 0 以下 |

结论的写法（按顺序判断，只限 AI-TOD-v2、Dome-S 短配方这个检测器与训练量）：
- a 推翻 → H12 被推翻。
- a 不推翻、b 推翻 → “增益可以由等量的继续训练得到”，H12 作为方法**被推翻**。
- a、b 不推翻、c 推翻 → “增益来自对检测器系统偏差的校准，不来自高分辨率像素”。
- a、b、c 不推翻、d 推翻 → “像素精修有效，但不优于在冻结特征上做同样的精修”：主张降为“RefineBox 式精修在极小目标上能挽回多少”，
  此时（且只在此时）追加两组比较 feat − orig、feat − ctrl（各 3 种子，同样的 bootstrap），作为对已发表思路在极小目标上的检验来报告。
- a、b、c、d 都不推翻 → “对极小目标，原图像素携带了冻结检测器特征中没有的定位信息：像素精修头优于等算力续训、无像素对照与特征精修对照”。
每个种子都必须通过（交集检验），所以不做多重比较校正。负结果照常登记；那时论文的贡献是 H9/H10/H11 的分解与这个负结果。

描述性（不参与判定）：head 挽回的比例 = (AP_vt(head) − AP_vt(orig)) / (AP_vt(oracle_both) − AP_vt(orig))，分母用已登记的 P1-H9-TEST-S*-ORBOTH-VT。

## 3. 精修头（head、box、feat 共用同一个网络与训练，只有窗口里的输入不同）

- **作用对象**：预测框边长 sqrt(w·h) < 16 px 的预测（very tiny + tiny）；其余预测不动。分数、类别、框的数量都不变（与 H9 的 oracle 一样只改框，所以 AP 变化只来自定位）。
- **输入**：以预测中心为中心、边长 S = max(16, c × sqrt(w·h)) 像素的原图窗口（越界补 0），双线性重采样到 64×64；c 为上下文倍数（调参）。
  另加标量：log w、log h（像素）、分数、类别嵌入（8 维）。
- **feat 臂的输入**：同一个窗口（同样的中心、S、64×64 输出），但从冻结检测器的骨干 4 层输出（Dome-S：通道 64/256/512/1024，步长 4/8/16/32，
  `configs/dome/Dome-S-AITOD.yml` 的 in_channels 与 feat_strides）上做 ROI Align（双线性，每层先经一个可训练 1×1 卷积降到 64 通道，4 层拼接为 256 通道）。
  RefineBox 的做法同样是“骨干特征金字塔 + ROI Align + 轻量网络”；这里为了只改变输入、其余完全相同，不照搬它的级联 Refiner 与 GIoU 损失（写明“RefineBox 式”，不说“复现”）。
  骨干权重与产生该预测的权重相同：Dome-DETR 在 test-only 时用 EMA 模型（`src/solver/det_solver.py:220`），所以取 best_stg2 的 EMA 权重；
  图像预处理与评测时相同（Resize 800×800、ConvertPILImage float32 scale，无均值方差归一化，`configs/dome/include/dataloader.yml:35-36`）。骨干只前向、不求梯度、BN 用评测模式。
- **网络**：4 个卷积块（3×3 卷积 + BN + ReLU，通道 32/64/96/128，每块后 stride 2），全局平均池化后与标量拼接，2 层 MLP 输出 4 个数。从头训练，不用预训练权重（避免引入外部数据与依赖）。
  三个臂只有第一个卷积的输入通道不同（head 3、box 3（全 0）、feat 256 + 4 个 1×1 降维层），其余参数相同；参数量写进第 8 节。
- **输出与解码**：(dx/S, dy/S, dlog w, dlog h)；新框中心 = 旧中心 + (dx, dy)，宽高 = 旧宽高 × exp(dlog)。每个量裁剪到 [−0.5, 0.5]（防止跳到别的目标）。
- **训练目标**：检测器在 train_sub 全部 13,317 张图上的预测，与 gt 一对一贪心匹配（IoU ≥ 0.1，`experiments/diag_size_center.match`，与 H9 相同）后，作用对象中被匹配的那些；目标是对应 gt 框的 4 个残差。损失：smooth L1（β = 0.1），4 项等权。未匹配的预测不参与训练，推理时照样被头处理。
- **训练**：AdamW，权重衰减 1e-4，余弦退火，固定 8 个 epoch，混合精度；头种子决定初始化与采样顺序。
  批次按图像组织（每批 8 张图的全部训练样本），三个臂相同——feat 臂必须逐图运行骨干，所以 head 与 box 也用同样的批次组成，保证优化过程只差输入。
  feat 臂的骨干前向时间计入它自己的训练时间，单独记录，不计入 T_head。
- **调参（只在 holdout、只用检测器种子 0）**：c ∈ {2, 3, 4} × 学习率 ∈ {1e-3, 3e-4}，共 6 个配置；按 holdout AP_vt 点估计选一个，并列时选较小的 c。
  box 臂用 head 选出的配置，不单独调参（它没有图像，c 对它无意义）。
  feat 臂**单独**按同一网格调参（c × 学习率，6 个配置，同样按 holdout AP_vt 选）：特征与像素的最佳上下文、学习率可能不同，只用 head 的配置会偏向 head。选定后把配置写进本文件第 8 节并提交，然后才生成 test 预测。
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
- feat 臂需要加载 Dome-S 模型并只跑骨干：通过 Dome-DETR 自己的配置加载机制与检查点（只调用、不复制、不改 third_party），所用位置先登记 manifest（附录）。
- 测试（写代码时一起写，跑过才算数）：窗口坐标与框坐标的正反变换；残差编码/解码往返；裁剪限幅；box 臂的图像输入确实为 0；固定种子两次训练结果相同；不改 ≥ 16 px 的预测；
  feat 臂的 ROI Align 窗口与像素窗口覆盖同一原图区域（合成特征图上核对坐标换算，含步长 4/8/16/32）；骨干在 eval 模式、无梯度；加载的 EMA 骨干对一张图的输出与 Dome-DETR 自己前向的骨干输出一致。
- 每个运行走 `scripts/run.py --phase P2 --hypothesis H12`；每个数字登记 `claims.yaml`。

## 6. 步骤（每步结束有可核对的产出；未经用户同意不开始训练）

0. **前置（不训练）**
   a. `/lit-check`：检索“对检测器输出的小框做第二阶段局部回归 / 精修”的已发表工作（检索词：tiny object box refinement second stage、small object localization refinement head、cascade refinement tiny objects），只登记打开过的页面；实质重叠时按 lit-check 流程报告用户。
   b. **评测代价**（STATUS Q-V2-1）：`np_cocoeval.accumulate` 的精度包络用的是逐个检测的 Python 循环（`eval/np_cocoeval.py:175-177`），改为等价的向量化“右侧累计最大”。要求与现实现**逐位相同**（单元测试 + holdout 实测），然后实测 test 上一次 accumulate 的时间与两份 test 评测同时在内存时的峰值内存。
      判定：1000 次的 test 比较 ≤ 6 小时则用 1000 次；否则用 500 次；峰值内存 > 55 GB 则先降内存（不改结果），否则不做比较。
   c. 把附录的 manifest 条目登记并通过 `verify_manifest.py`。
1. 检测器种子 0/1/2 在 train_sub 上的预测（`make_cmd --mode test --eval-split train_sub`，需在 make_cmd 加这个划分；只用于训练头）。holdout 预测只需种子 0（已有，P1-H2-20261121-223620-s0），因为调参只用种子 0。
2. 写 head/box/feat 代码与测试，跑测试看到输出，提交。
3. 种子 0 holdout 调参：head 6 个配置、feat 6 个配置；选定后写入第 8 节并提交。实测 T_head，按第 4 节算 N，写入第 8 节并提交。
4. 三个种子的 head、box、feat 训练与 test 推理；三个种子的 ctrl 续训与 test 推理。
5. 每个 test 预测文件 `eval.evaluate` 一次（**一次只跑一个**：test 评测常驻约 28 GB，见 STATUS 2026-11-23 故障）；12 个比较（head−orig、head−ctrl、head−box、head−feat，各 3 种子）；
   仅当第 2 节的 d 推翻时再加 feat−orig、feat−ctrl（6 个）。
6. 按第 2 节判定，登记，更新 STATUS 与 PROTOCOL，`/phase-gate P2`。

算力估计（**估计，不是实测**）：train_sub 推理每种子约 20 分钟（按 test 14,018 张约 22 分钟外推）；头训练每臂每种子预算 ≤ 1 小时（feat 另加骨干前向，未测）；
ctrl 每种子 N × 约 45 分钟；test 评测每个约 40 分钟 × 12 份新预测；比较 12（或 18）个，每个的时间取决于步骤 0b。合计约 3–4 天机器时间，比较部分可能更长。

## 7. 已知偏差与威胁

- 调参网格的花费不计入 T_head，而 ctrl 没有网格：这偏向 head。抵消措施：ctrl 的时间向上取整再 +1 epoch。结论中写明。
- 匹配阈值 IoU ≥ 0.1 宽松：一些训练目标可能是邻近的另一个目标。与 H9 的 oracle 相同的定义，不改。
- holdout 只有 701 张，调参的选择可能不稳定；test 只评一次，不回头调参。
- 结论只对 Dome-S 短配方成立；完整训练的检测器（公开权重）的欠拟合程度不同，不外推。VisDrone 上是否成立属于 H7，另行预登记。
- feat 臂只用**骨干**特征（与 RefineBox 相同的选择），不用 Dome-DETR 编码器之后的特征（同样 256 通道、步长 4/8/16/32）；编码器特征可能更好。
  若 d 成立，结论只能写“优于骨干特征上的精修”，不能写“优于任何特征”。
- feat 不是 RefineBox 的复现（没有级联 Refiner、没有 GIoU 损失、检测器不同）；论文中只能称“RefineBox 式的特征精修对照”。
- 精修可能把重复检测都拉到同一个 gt 上：重复检测本来就是误检，AP 影响应小；在误差分解（`error_breakdown`）中报告 duplicate 数的变化。

## 8. 提交后追加的选择（按时间顺序，只追加）

**2026-11-23，步骤 2（写代码时；此时没有任何 H12 训练或精修结果）**。代码：`experiments/h12/`（geometry、model、dome_backbone、data、build_samples、refine），测试 `tests/test_h12.py`（13 项，`verify_all.sh` 第 15 步）。
设计没有规定、写代码时确定的实现细节（三个臂相同，除非注明）：
1. 卷积块：“每块后 stride 2”实现为 3×3 卷积 stride 2（padding 1）+ BN + ReLU，64→32→16→8→4。MLP 隐藏层 128；最后一层权重与偏置初始化为 0（初始输出 = 不改框）。
2. 损失作用在**未裁剪**的输出上；裁剪 [−0.5, 0.5] 只在解码时做（训练目标也不裁剪）。
3. 窗口采样：三个臂都用 `grid_sample`（双线性、越界补 0、align_corners=False），特征步长 s 的格子 k 覆盖原图 [k·s, (k+1)·s)。
   S ≤ 64 px、输出 64×64，所以每个输出格点单点双线性即重采样。不用 torchvision `roi_align`：它在 [−1, 0) 内取边缘值，与设计的“越界补 0”不同。
   合成特征图测试核对了像素与步长 4/8/16/32 的窗口覆盖原图同一区域。
4. feat 臂按设计“每层先经 1×1 卷积”：先降维到 64 通道再采样（逐点线性映射与采样可交换，只在越界补 0 处差一个偏置项）。
5. 精度：冻结骨干在 fp32、no_grad 下前向（与 Dome 评测相同，`use_amp: False`）；头与降维层用 fp16 autocast + GradScaler；推理也用 fp16 autocast，每次最多 256 个窗口。
6. 调度：按迭代余弦退火到 0，无预热；批次 = numpy `default_rng(头种子)` 每个 epoch 一个新排列中连续 8 张图（只含有训练样本的图）的全部样本。
7. 类别嵌入的类别数 = gt 中最大类别 id + 1（AI-TOD 为 9）。要求图像为 800×800（AI-TOD 全部如此）；不是则报错，不静默缩放。
8. 可复现性：CPU 上固定种子两次训练逐位相同（测试）；CUDA 上 feat 臂对特征求梯度，`grid_sample` 反向用原子加，不保证逐位可复现。
9. 训练样本：`experiments/diag_size_center.match`（maxDets 1500，在**全部**预测上匹配，与 H9 相同），再保留预测框边长 < 16 px 的匹配对。
10. 可训练参数量（`refine.py` 的 n_params_trainable，冒烟运行读出；正式值以训练运行的 metrics.json 为准）：head 204,324；box 204,324；feat 396,228（多出的 191,904 是 4 个 1×1 降维层，以及第一个卷积的 256 输入通道）。
11. T_head 的计法（比第 4 节更严格）：除第 4 节的三项外，**再计入**构建训练样本（`build_samples`，CPU 匹配）的运行时间；全部按 run_card 起止时间（墙钟），不只是 GPU 时间。
12. 仍未写的代码：ctrl 的每 epoch 存档适配层与 `make_cmd` 的训练 `--resume`（第 4、5 节）；在开始 ctrl 之前写、测，并在本节写明选模用 AP_vt 还是退路的总 AP。

冒烟运行（不登记，不是结果）：holdout 前 40 张图、gt 加抖动当预测，三个臂各 2 个 epoch，GPU、AMP、2 个数据进程，CLI 训练→推理→重新加载权重推理，输出逐字节相同。

## 附录：需要登记的 manifest 条目（已在锁定提交 2dde3bc 上 Read 确认行号，**尚未写入** `third_party/extraction_manifest.yaml`）

| id | 文件:行 | 锚点 | 用途 |
| --- | --- | --- | --- |
| dome.solver.state_dict | src/solver/_solver.py:194 | `def state_dict(self):` | 检查点保存全部带 state_dict 的属性与 last_epoch |
| dome.solver.load_state_dict | src/solver/_solver.py:209 | `def load_state_dict(self, state):` | `-r` 恢复 last_epoch 与各状态 |
| dome.solver.resume_initial_eval | src/solver/det_solver.py:45 | `if self.last_epoch > 0:` | 续训开始时评测起点模型 |
| dome.solver.start_epoch | src/solver/det_solver.py:63 | `start_epoch = self.last_epoch + 1` | 续训轮数 = epoches − 12 |
| dome.solver.save_best_stg2 | src/solver/det_solver.py:146 | `self.state_dict(), self.output_dir / "best_stg2.pth"` | stop_epoch 之后只在提升时写 best_stg2 |
| dome.train.resume_arg | train.py:75 | `parser.add_argument("-r", "--resume", ...` | 续训参数 |
| dome.solver.val_uses_ema | src/solver/det_solver.py:220 | `module = self.ema.module if self.ema else self.model` | test-only 用 EMA 权重 → feat 臂取 EMA 骨干 |
| dome.cfg.s_aitod_backbone_channels | configs/dome/Dome-S-AITOD.yml:33 | `in_channels: [64, 256, 512, 1024]` | Dome-S 骨干 4 层通道 |
| dome.cfg.s_aitod_feat_strides | configs/dome/Dome-S-AITOD.yml:34 | `feat_strides: [4, 8, 16, 32]` | 步长（行 34 为 HybridEncoder 段；行 26 为 DomeTransformer 段，同值） |
| dome.cfg.val_resize | configs/dome/include/dataloader.yml:35 | `- {type: Resize, size: [800, 800], }` | 评测预处理（行 11 为训练段同文） |
| dome.cfg.val_convert | configs/dome/include/dataloader.yml:36 | `- {type: ConvertPILImage, dtype: 'float32', scale: True}` | 只缩放到 [0,1]，无均值方差归一化 |

另：feat 臂加载模型、前向骨干所需的配置加载与模型构建入口，在写代码前按 `/extract` 确认并追加。

**2026-11-23，步骤 0b 判定（test 实测之后、任何 H12 test 预测之前）**：test 上（env-dfine，P2-H12-20261123-145620-s0）自助法每次重采样 8.66 s（P2-H12-COST-TEST-FAST-S），
外推一次 test 比较 1000 次 = 6.07 h（P2-H12-COST-TEST-1000-H）> 6 h → 按第 6 节步骤 0b 的规则，**H12 全部比较（12 个，或 d 推翻时 18 个）统一用 500 次**，
外推 3.67 h/个（P2-H12-COST-TEST-500-H）。峰值内存 50.8 GB（P2-H12-COST-TEST-PEAKMEM）≤ 55 GB → 不改内存；比较一次只跑一个，期间不并行其他大内存任务。
1000 次只超出阈值约 1%，但规则是预先写定的，照规则执行，不调整阈值。

**2026-11-23，步骤 3 第一次调参运行失败后的修正（任何 H12 训练完成之前）**：第 8 节第 7 条“AI-TOD 全部为 800×800”是我的错误假设。
AI-TOD-v2 中 train_sub 有 3 张（800×788、800×799、800×801）、test 有 4 张（800×787、800×797、800×782）不是 800×800，holdout 没有。
第一个调参运行（P2-H12-20261123-162226-s0，head c=2 lr=1e-3）在读到 `trainval/12286.png`（800×801）时按代码里的检查报错退出（退出码 1，保留），没有产生任何结果。
修正为与 Dome-DETR 相同的处理（Dome 评测时把图像 Resize 到 800×800、预测再映射回原图坐标，manifest `dome.transforms.resize`、`dome.cfg.val_resize`）：
head 臂在**原图**上按原图坐标取窗口（任意尺寸）；feat 臂的骨干输入用 Dome 的预处理（v2.Resize([800, 800]) + /255），窗口坐标乘以 (800/W, 800/H)。
测试：非方形图像上 feat 窗口与像素窗口覆盖原图同一区域；真实的 800×801 图像上预处理与 Dome 的 Compose 逐元素相同；训练玩具数据含一张 800×788 图像（tests/test_h12.py 14/14）。
步骤 3 从 head c=2 lr=1e-3 重新开始；种子 0 的训练样本（P2-H12-20261123-162102-s0）不受影响（只用标注与预测，不读图像），沿用。

**2026-11-23，步骤 3 调参结果与选定配置（任何 H12 test 预测之前）**：12 个调参运行全部退出码 0、allow_dirty false（链脚本日志对应关系见各论断的 statement）。holdout AP_vt（点估计，单次运行，无区间）：

| 臂 | c | lr | AP_vt | 论断 |
| --- | --- | --- | --- | --- |
| head | 2 | 1e-3 | 0.11127 | P2-H12-TUNE-HEAD-C2-LR1E3-VT |
| head | 2 | 3e-4 | 0.11009 | P2-H12-TUNE-HEAD-C2-LR3E4-VT |
| head | 3 | 1e-3 | 0.10877 | P2-H12-TUNE-HEAD-C3-LR1E3-VT |
| head | 3 | 3e-4 | 0.10987 | P2-H12-TUNE-HEAD-C3-LR3E4-VT |
| head | 4 | 1e-3 | 0.11113 | P2-H12-TUNE-HEAD-C4-LR1E3-VT |
| head | 4 | 3e-4 | 0.10899 | P2-H12-TUNE-HEAD-C4-LR3E4-VT |
| feat | 2 | 1e-3 | 0.10511 | P2-H12-TUNE-FEAT-C2-LR1E3-VT |
| feat | 2 | 3e-4 | 0.10269 | P2-H12-TUNE-FEAT-C2-LR3E4-VT |
| feat | 3 | 1e-3 | 0.10716 | P2-H12-TUNE-FEAT-C3-LR1E3-VT |
| feat | 3 | 3e-4 | 0.10676 | P2-H12-TUNE-FEAT-C3-LR3E4-VT |
| feat | 4 | 1e-3 | 0.10309 | P2-H12-TUNE-FEAT-C4-LR1E3-VT |
| feat | 4 | 3e-4 | 0.10505 | P2-H12-TUNE-FEAT-C4-LR3E4-VT |

（表中数值为论断值四舍五入到 5 位，原值以 claims.yaml 为准。）按第 5 节规则（最高点估计，并列取较小 c；本次无并列）：
**head：c=2、lr=1e-3；box：同 head（c=2、lr=1e-3）；feat：c=3、lr=1e-3。** 种子 1、2 与 test 一律用这些配置，不再调整。
说明：这是 6 个配置中的最大值，作为 holdout 上相对原预测（P1-BASE-HOLDOUT-3）的效果估计有向上的选择偏差；head 前两名（c=2 与 c=4，lr=1e-3）相差约 0.0001，选择本身不稳定（第 7 节已列此风险）。holdout 数字不用于任何结论。
更正第 8 节第 7 条：类别嵌入的类别数按“gt 最大类别 id + 1”计算，AI-TOD-v2 的类别 id 为 0–7，所以是 **8**，不是括号中写的 9（训练运行 metrics.json 的 n_cls = 8；第 10 条的参数量即按 8 类计）。
种子 1、2 的 train_sub 样本：P2-H12-20261123-191943-s1、P2-H12-20261123-192045-s2（同一链中生成）。

**2026-11-23，步骤 3 实测 T_head 与 ctrl 轮数 N（任何 H12 test 评测之前）**：按第 4 节与第 8 节第 11 条，全部用 run_card 起止时间（墙钟，秒）：

| 部分 | 运行 | 墙钟 s |
| --- | --- | --- |
| 检测器种子 0 在 train_sub 上推理 | P2-H12-20261123-134300-s0 | 1472 |
| 构建训练样本 | P2-H12-20261123-162102-s0 | 77 |
| 头的最终训练（选定配置 head c=2 lr=1e-3；墙钟含 holdout 推理，多算，对 head 更严） | P2-H12-20261123-162735-s0 | 425 |
| 头在 test 上推理（不评测；14,018 张，精修 6,842,101 个框） | P2-H12-20261123-192356-s0 | 338 |
| **T_head** | | **2312（38.5 min）** |

T_epoch：短配方每个训练 epoch 的 `Total time`（不含每 epoch 的验证），三个种子 epoch 1–11 的最小值 40:34 = 2434 s（`outputs/P0-H0-20261121-094401-s2/log.txt`），最大 45:24（种子 0 epoch 10）；首个 epoch 含启动（54–57 min）不用。
T_head < 任一测得的 epoch 时间 → ceil(T_head / T_epoch) = 1，取哪个 epoch 都一样 → **N = max(2, 1 + 1) = 2**（ctrl 续训 2 个 epoch，约 81–91 min，≥ 2 × T_head）。
test 推理的第一次尝试 P2-H12-20261123-192323-s0 因命令漏写 `--out {out}`，argparse 报错退出（退出码 2，1 s，未读任何数据），保留；P2-H12-20261123-192356-s0 为重跑。
test 推理文件 `refined_test.json` 即步骤 4 中种子 0 head 臂的 test 预测（同一权重、同一配置），步骤 4 不重复生成；在全部 test 预测齐备前不评测。

**2026-11-23，ctrl 代码与步骤 4 的做法（任何 ctrl 运行之前）**：
1. **选模指标用 AP_vt（不是退路）**：每 epoch 存档适配层已写成并测试（`geophys/adapters/dome_detr/epoch_ckpt.py`，只在 `GEOPHYS_SAVE_EVERY_EPOCH=1` 时生效，
   把 TASKS["detection"] 换成 DetSolver 的子类；不复制训练循环，fit 期间把 det_solver 模块里的 `evaluate` 包一层，评测返回后存 `epoch<编号>.pth`；manifest 新增 14 个条目，verify_manifest 91 项通过）。
   `make_cmd --mode train` 新增 `--resume <检查点>`（Dome 的 `-r`）与 `--save-every-epoch`。测试：tests/test_h12_ctrl.py 6/6、tests/test_launch.py 12/12。
2. 续训前核对（读检查点）：三个种子的 best_stg2.pth 都是 last_epoch = 11（最后一个 epoch），含 model、ema（updates 39948）、optimizer、lr_scheduler（里程碑 6/9 已过，学习率 1.28e-5 / 1.28e-4）、
   lr_warmup_scheduler（last_step 39948 ≥ 500，续训不会重新预热）。EMA 衰减：配置 0.9999 与 ema_restart_decay 0.9999 相同，续训与原训练后几个 epoch 一致。
   所以 ctrl = `-r best_stg2.pth`、`epoches = 12 + N = 14`（训练 epoch 12、13），其余覆盖项与原训练命令逐字相同（batch 4、里程碑 [6,9]、policy.epoch 8、stop_epoch 8），种子 = 检测器种子。
   ctrl 有 2 个额外 epoch，不会触发 Dome 的 patience（6）重载。
3. GPU 冒烟（不登记，不是结果；临时目录）：种子 0 的 best_stg2 续训 1 个 epoch，训练集换成 701 张的 train_probe、验证 holdout。续训起点评测的总 AP = 0.211878820177357，
   与 test-only 评测同一检查点的 P1-BASE-HOLDOUT-1 逐位相同；epoch0012.pth 与 Dome 自己同一 epoch 写的 best_stg2.pth 的 model、EMA 逐元素相同；EMA updates 39948 → 40123（175 步 = 701/4），预热步数接着走、未重新预热。
4. **ctrl 选模规则**（`experiments/h12/select_ctrl.py`）：候选 {起点 epoch 11 = 原检查点, epoch 12, epoch 13}，各自导出 holdout 预测（`make_cmd --mode test --eval-split holdout`），
   `eval.evaluate --backend np` 取 AP_verytiny，取最大；**并列取额外轮数少者**（含起点）。起点的 holdout 预测：种子 0 用已有的 P1-H2-20261121-223620-s0（与续训起点评测逐位相同的总 AP），种子 1、2 新导出；三个起点都用 np 后端重新评测，保证同一评测方式。
   选中起点 → ctrl 的 test 预测就是 orig 的 test 预测（第 4 节），否则对选中检查点导出 test 预测一次。
5. **步骤 4 的各臂运行**：配置用第 8 节选定值；头种子 = 检测器种子；样本：种子 0 P2-H12-20261123-162102-s0、1 P2-H12-20261123-191943-s1、2 P2-H12-20261123-192045-s2；
   orig 的 test 预测：种子 0 P0-H0-20261120-205956-s0、1 P0-H0-20261121-091839-s1、2 P0-H0-20261121-202225-s2（均为 best_stg2）。
   种子 0 的 head 与 feat 直接用调参时以选定配置训练的权重（P2-H12-20261123-162735-s0、P2-H12-20261123-175554-s0：同一配置、同一样本、同一头种子，再训练一次只是重复），
   head 的 test 推理已有（P2-H12-20261123-192356-s0），feat 只做 test 推理；种子 0 的 box 与种子 1、2 的三个臂训练时直接 `--infer` test。test 预测在步骤 5 之前都不评测。

**2026-11-23，步骤 4 中的故障与修正（任何 H12 test 评测之前）**：步骤 4 链在种子 1 的 head 运行（P2-H12-20261123-224334-s1，退出码 3221226505）上崩溃：头训练 8 个 epoch 完成（head.pt 已写，损失 0.062808），
在 test 推理时 CUDA device-side assert（`srcIndex < srcSelectDimSize`，embedding 越界）。原因：Dome 有 9 个类别输出，AI-TOD-v2 的标注只有 id 0–7；种子 1 的 test 预测里有 8 个 id 8 的框（共 12.5M 个），
种子 2 的有 73 个，种子 0 的没有；类别嵌入大小按 gt 的最大 id + 1 = 8，id 8 越界。这是我的实现错误（第 8 节第 7 条只考虑了 gt）。
修正：`refine()` 对 id ≥ n_cls 的预测**不精修**（头没见过该类，训练样本里也没有），在 stats 里记 `n_skipped_unknown_class`；三个臂、所有种子相同。
对已完成的结果无影响：种子 0 的 test 预测没有 id 8（head P2-H12-20261123-192356-s0、feat P2-H12-20261123-223319-s0、box P2-H12-20261123-223952-s0）、holdout 调参的预测也没有（调参运行未崩溃，代码路径相同）。
测试：tests/test_h12.py 15/15（新增 `test_refine_skips_classes_the_head_has_not_seen`）。失败的运行 P2-H12-20261123-224334-s1 保留，不登记；种子 1 的 head 从头重跑（头种子相同，结果应与失败运行的 head.pt 一致，但 CUDA 上不保证逐位可复现，第 8 节第 8 条）。
受影响的预测极少（种子 1 的 test 预测 8 个、种子 2 的 73 个，至多这些中的小框保持原样；各臂处理相同），对 AP 的影响未单独测量，也没有理由让它偏向某一个臂；写在这里。

**2026-11-24，步骤 4 完成与步骤 5 的运行方式（任何 H12 test 评测之前；用户同意继续）**：
1. 步骤 4 完成：12 个新 test 预测文件齐备（head、box、feat、ctrl 各 3 个种子）。ctrl 三个种子的 holdout 选模都选了 epoch 13（论断 P2-H12-CTRL-SEL-*），所以 ctrl 的 test 预测都是续训 2 个 epoch 的检查点，不是 orig。
   test 预测所用的 orig：P0-H0-20261120-205956-s0、P0-H0-20261121-091839-s1、P0-H0-20261121-202225-s2；其 `eval.evaluate` 已有（P0-H0-20261120-214659-s0、P0-H0-20261121-094401-s1、P0-H0-20261121-204759-s2，`--backend both`）。
2. 每个新 test 预测文件各跑一次 `eval.evaluate --dataset aitodv2 --backend np`（np 后端即比较所用的实现；orig 已用 both 核对过 precision 一致）。一次只跑一个。
3. 比较：`eval.compare --dataset aitodv2 --pred-a <臂> --pred-b <对照> --n-boot 500 --seed 0`，指标一次给出：AP AP50 AP75 AP_verytiny AP_tiny AP_small AP_medium
   （判据 a 用 AP_verytiny、AP75 与四个尺寸档；b、c、d 用 AP_verytiny；其余指标仅描述）。差 = pred-a − pred-b。bootstrap 种子 0，12 个比较相同。
4. 运行顺序（按第 2 节“按顺序判断”）：head 的评测 → a（head−orig，3 个种子）→ ctrl 的评测 → b（head−ctrl）→ box 的评测 → c（head−box）→ feat 的评测 → d（head−feat）。
   即使 a 或 b 先被推翻，也把 12 个比较都跑完并登记（它们已预登记，结果不依赖顺序），除非用户要求停止。
5. 不并行（峰值内存约 51 GB）；期间不在本机运行其他大内存任务。预计：评测 12 × 约 40 分钟 + 比较 12 × 约 3.7 小时（估计，来自 P2-H12-COST-TEST-*，不是这些文件的实测）。
- 2026-11-26 步骤 5 完成（STEP5 DONE 22:59，24 个运行退出码均为 0）：12 个比较登记为 P2-H12-TEST-{A,B,C,D}-S{0,1,2}-*（36 条，check_claims 通过）。按第 2 节顺序判断：**(a) 在三个种子上都成立 → H12 被推翻**（AP_vt 与 AP75 区间下界 ≤ 0，AP_small 区间上界 < 0）。b、c、d 的 AP_vt 区间三个种子都含 0。a 被推翻，因此“d 推翻时追加 feat−orig、feat−ctrl”的条件不满足，不追加。描述（不参与判定）：续训 2 epoch 的总 AP 比 head 高，三个种子区间上界 < 0（P2-H12-TEST-B-S*-AP-CIHI）。
- 2026-11-26 失败原因诊断（holdout，种子 0，描述，P2-H12-DIAG-*）：head 使 very tiny 的 |对数尺度误差| 中位数下降，中心误差中位数几乎不变 → 头学到的是尺寸校准，与 c（无像素对照不差于 head）一致；head 的 AP_small 低于原预测（< 16 px 的预测中有属于 16–32 px 目标的，被一并精修；**推测，未单独检验**）；ctrl epoch 13 的 very tiny hit@0.75 不低于 head，且漏检与重复检测更少。决定（用户授权“看结果后作最佳决定”）：不再做精修头的改版（像素无贡献、远不及续训），转 H13：先导测训练量与 very tiny 定位的关系（PROTOCOL H13）。
