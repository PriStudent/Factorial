# 项目状态

**v2 重构（2026-11-22，见 PROTOCOL 第 0 节）**：研究问题改为“极小目标的 AP 损失在哪里、多少可挽回、多少受标注限制、可挽回部分能否在小算力下学到”。
原因（均已登记）：PSF 物理模型描述不了真实标注框（P1-ORACLE-*；P1-REFINE-HOLDOUT-1..4），P1 退路“物理辅助损失”用的是同一模型，**不做**（是取舍，不是检验结果）。
- H8（预登记）**被推翻**，依据现在是条件 (c)：holdout 上 class_prior 使 AP_vt 下降，配对 bootstrap 区间上界 < 0（P1-H8-CLSPRIOR-VT-DELTA、P1-H8-CLSPRIOR-VT-CIHI）。条件 (a)（修中心增益 ≥ 修尺寸）在 holdout 上成立（P1-H8-ORCENTER-VT vs P1-H8-ORSIZE-VT），但在 **test 种子 0（同一检查点）上不成立**：中心增益 0.032 < 尺寸增益 0.050（P1-H8-TEST-S0-ORCENTER-VT、P1-H9-TEST-S0-ORSIZE-VT）。holdout 只有 701 张，(a) 的 holdout 结果不应再被当作结论；“中心比尺寸重要”**撤回**。test 上 ratio_w/ratio_h 为 0.61/0.57（P1-H8-TEST-S0-SIZEINFO-W/H），(b) 仍不成立
- 探索（非预登记）：匹配预测换成 gt 框后 holdout AP_vt 0.103 → 0.558（P1-H9-HOLDOUT-ORBOTH-VT）。据此预登记 H9–H12。
- **H9 在 test 上 Dome-S 三个种子全部“支持”**（预登记标准）：oracle_both AP_vt / 原 AP_vt = 5.95、5.86、5.60 倍（P1-H9-TEST-S0/S1/S2-ORBOTH-VT）；单项修正最大增益（三个种子都是尺寸）占 oracle_both 增益 0.14、0.15、0.11 < 1/3（P1-H9-TEST-S*-ORSIZE-VT）。公开权重（官方协议）Dome-S 3.57 倍、Dome-M 3.19 倍（P1-H9-REL-DOMES/DOMEM-ORBOTH-VT）；Dome-L 3.16、BUTR-S 3.75、BUTR-L 2.98 倍（P1-H9-REL-DOMEL/BUTRS/BUTRL-ORBOTH-VT）——8 个预测集全部 ≥ 2 倍，**H9 按预登记标准被支持**。holdout 上 oracle_size 与 oracle_center 的区间重叠（P1-H8-ORSIZE-VT-CILO/CIHI、P1-H8-ORCENTER-VT-CILO/CIHI）
- H11（P1-H11-V1V2-HIT75-VT）：v1 当预测时 v2 very tiny hit@0.75 = 0.894，Dome-S 三种子 0.065–0.070（P1-H11-DOMES-HIT75-VT-S0/S1/S2）→ 按预登记标准“支持”，但 identical_frac 0.964（P1-H11-V1V2-IDENT-VT）：v2 大多保留 v1 原框，这是**弱证据**，不能说明标注噪声小
- **H10（2026-11-23）**：同一检查点在训练图像探针（train_sub 随机 701 张）上 very tiny hit@0.75 = 0.063，holdout 0.071，比值 0.89（P1-H10-TRAIN-HIT75-VT、P1-H10-HOLDOUT-HIT75-VT）→ 按预登记判定：**误差在训练图像上同样存在**，不是泛化差距。本身区分不了“容量/训练量不足”与“标注噪声”；但公开权重（完整训练，官方协议）在同一 v2 标注上达到 0.18–0.23（P1-H10-REL-*-HIT75-VT），所以短配方的 0.07 不是标注造成的上限——至少到 0.23 为止，是模型/训练量的问题（推断，未单独检验）
- **H12 被推翻（2026-11-26，test，三个种子）**：条件 (a) 在每个种子上都成立（P2-H12-TEST-A-S*-VT-CILO、-AP75-CILO、-SMALL-CIHI）。像素精修头对 AP_vt 无可靠增益、AP_small 下降；b/c/d 的 AP_vt 区间都含 0；续训 2 epoch 的总 AP 更高（P2-H12-TEST-B-S*-AP-CIHI，描述）。holdout 诊断（P2-H12-DIAG-*）：头只校准了尺寸，没有改善中心。下一步 H13：先导（holdout，种子 0）测从 epoch 13 继续训练时 very tiny 定位是否继续改善，之后再预登记方法比较
- **H13 先导（2026-11-27，holdout，种子 0，描述）**：从 epoch 13 续训到 19，总 AP 0.212→0.282、AP_vt 0.103→0.134、very tiny hit@0.75 0.071→0.0995，中心与尺度误差都下降，epoch 19 未饱和（P2-H13-PILOT-*，对照起点 P2-H12-DIAG-ORIG-*）。含义：12 epoch 短配方严重欠训练，此前在它之上的方法结论（H8、H12）只对欠训练检测器成立。下一步待用户决定（见 PROTOCOL H13）
- **H14 量化探针（2026-11-27，探索，holdout，种子 0，不训练）**：AI-TOD-v2 框坐标为整数像素。把 < 16 px 预测框的边取整到像素格：epoch 19 的 very tiny hit@0.75 0.0995→0.138、hit@0.9 0.003→0.027，总 AP 0.282→0.286，但 AP_vt 0.134→0.129（P2-H14-PROBE-E19-*）；按 IoU 阈值分解（P2-H14-20261127-095056/095058-s0，未登记）：very tiny 在 0.55–0.65 损失、≥ 0.70 获益——整数框的 IoU 只能取离散值，硬取整不是最优解码。用户目标（2026-11-27）：做出相对领域有强新颖性的贡献；H14 方向的新颖性复核进行中（候选来源只来自检索结果，尚未打开，未登记）
- **H14 解码探针（2026-11-27，探索，holdout，种子 0，epoch 19）**：不用 gt 的解码（选择性取整、全局 σ 的期望命中解码）最多使总 AP +0.004、AP_vt +0.002（P2-H14-DEC-*，单次无区间，可能是噪声）。**用 gt 的上限**：每条边只在 floor/ceil/原值中选（每边移动 < 1 px），总 AP 0.282→0.365、AP_vt 0.134→0.267、AP75 0.244→0.401（P2-H14-DEC-ORACLE-*）。含义：very tiny AP 的大部分取决于每条边“向哪个整数取整”这一二值决策；全局不确定性无法做出这个决策，需要逐框信息。下一步（待预登记）：能否从图像/特征学到这个决策（复用 H12 的冻结检测器 + 头的基础设施，目标改为每边三分类）
- **H14 先导与诊断（2026-11-27，探索）**：(1) 冻结检测器上的每边 floor/ceil/keep 分类头：holdout 准确率 0.548，无像素对照 0.536，每边多数类 0.535；AP_vt 0.103→0.106（P2-H14-LAT-*）——冻结特征上几乎学不到。(2) 检测器自身是否知道标注在哪个整数：round(p) 命中标注的比例（标注为 floor/ceil 时），本项目检测器 0.54–0.55，公开权重 S/M/L（官方协议）0.570/0.580/0.584，very tiny 0.587/0.599/0.606（P2-H14-ROUND-*）：高于 0.5、随训练与容量缓慢上升，但远未饱和。**故障**：rounding_acc 第一次运行（P2-H14-20261127-102505…102744-s0，保留，未登记）用浮点 == 比较，而标注 json 里有 65.99999999999999 这类值，准确率被低估为 0.43–0.46；已改为 1e-6 容差（511416d），测试覆盖
- **H14-A 整数格 AP 地板（2026-11-27，预登记 docs/phases/P2_H14A_quantization_ceiling.md，分析，不是方法）**：AI-TOD-v2 test 上，对 <16 px 预测框每条边做 gt-oracle floor/ceil/keep 后 eval.evaluate。本项目短配方 3 个种子：AP 0.178-0.180 → 0.245-0.249、AP_vt 0.072-0.078 → 0.154-0.162、AP75 0.123-0.124 → 0.232-0.238（P2-H14A-OURS-S0/S1/S2-ORACLE-*）。公开权重 S/M/L（官方协议）：AP_vt 0.174/0.192/0.200 → 0.330/0.354/0.366，AP_vt 绝对增益 +0.156/+0.162/+0.167——地板随容量增大。AP_small 增益只有 +0.016-+0.028，效应集中在 <16 px 框。lit-check（related_work_log.md 2026-11-27）三候选低重叠；Murrugarra-Llerena CVPRW22/WACV25 PDF 与 HTML 均 HTTP 403，不引用
- **H14 方法先导（2026-11-27，探索，holdout，种子 0，n_boot=500）**：lattice 损失（weight 1.0）从 epoch 13 续训 epoch 14/15，与 plain 续训同配方/LR/数据顺序对照。**停止**：方法目标（单元格命中标签比例）未改善——lattice 臂 0.536 vs plain 0.538（P2-H14-PILOT-LAT-E15-ACC-CELL、P2-H14-PILOT-PLAIN-E15-ACC-CELL），最大单元格平均质量 0.303 vs 0.313（P2-H14-PILOT-LAT/PLAIN-E15-MASS），lattice 损失两个 epoch 只从 1.70 降到 1.69（训练日志）；总 AP 差 +0.0012 95% CI [−0.0056, +0.0047]（P2-H14-PILOT-CI-E15-AP-DELTA/CILO），AP_verytiny 差 +0.0035 CI [−0.00039, +0.00539]（P2-H14-PILOT-CI-E15-VT-*），epoch 14 AP_verytiny 差 +0.0025 CI [−0.00038, +0.00324]（P2-H14-PILOT-CI-E14-VT-*）——所有 CI 含 0，按 kill 判据（标签准确率需明显胜过 plain）**不支持方法**。可能原因（不分离）：冻结特征已显示每边 floor/ceil/keep 从特征学不动（P2-H14-LAT-*），续训阶段 LR = 1.3e-5 也极小。下一步由用户决定
- **H14 第三方引用**：lattice_export 与 lattice_loss 共新增 19 个 dome.* 清单条目（verify_manifest 110 项通过）；DomePostProcessor / DomeCriterion 以子类 + register(force=True) 注入；GEOPHYS_LATTICE_EXPORT 关闭时 post-processor 与原实现逐元素相同，lattice_weight=0 时 criterion 与原实现逐元素相同（tests/test_lattice_export.py 7/7，verify_all steps 17-18 通过）
- **H14-A A2/A3/bootstrap 完成（2026-11-28 至 11-30，预登记 P2_H14A_quantization_ceiling.md，分析，不是方法；按预登记只报 delta 与 95% CI，status 一律 neutral；240 条论断 P2-H14A-{OURS-S0,OURS-S1,OURS-S2,DOMES,DOMEM,DOMEL}-{DECODE,DIAG,CI-ORACLE,CI-DECODE}-*，check_claims 684 ok）**。CEIL = 6 个臂 `--lattice-export` 重新推理的原始连续预测。**偏离预登记**：预登记写 CEIL-OURS = H13 e19，实际本项目 3 个臂用 P0-H0 epoch-12 检查点（best_stg2.pth），以便与 A1 oracle.json（由 P0-H0 预测生成）一致。
  - **A1 区间（ORACLE-PE − CEIL，按图像配对 bootstrap n=500）**：6 个臂的 AP、AP75、AP_vt、AP_t、AP_s 差的 CI 全部不含 0。AP_vt：本项目 +0.082/+0.085/+0.084，公开 S/M/L +0.156 [+0.139,+0.174] / +0.162 [+0.145,+0.182] / +0.167 [+0.145,+0.190]；AP +0.067–0.069（本项目）、+0.102–0.104（公开）（P2-H14A-*-CI-ORACLE-*）。三个公开臂的 AP_vt 区间互相重叠，“地板随容量增大”只是点估计趋势，区间不能区分 S/M/L
  - **A2 盲解码（DECODE tau=0 − CEIL）**：本项目 3 种子 AP、AP75、AP_vt、AP_t 差的 CI 全含 0，AP_s 三种子均下降（−0.0073/−0.0068/−0.0058，CI 上界 < 0）。公开权重 AP +0.0032/+0.0051/+0.0045（CI 不含 0），AP_vt +0.0063 [+0.00004,+0.0139] / +0.0183 [+0.0098,+0.0310] / +0.0059 [−0.0020,+0.0147]，AP_s 在 M、L 上下降（P2-H14A-*-CI-DECODE-*）。盲解码只关闭 oracle 地板的约 3–5%（总 AP），且本项目检测器上没有可靠收益
  - **A3 诊断**：最大单元格平均质量本项目 0.280–0.282，公开 S/M/L 0.445/0.471/0.483；argmax 单元格命中整数标注比例 0.529–0.530 vs 0.565/0.575/0.580，round(均值) 命中比例 0.540 vs 0.570/0.580/0.584——六个臂上 argmax 单元格都不比 round(均值) 好；argmax 与 round 不同的比例 0.233–0.242 vs 0.143/0.129/0.120（P2-H14A-*-DIAG-*）。含义：检测器自身的边分布只弱地携带“向哪个整数取整”的信息，随容量缓慢上升，远未达到 oracle 所需
  - **A4（描述）**：短配方 → 完整训练、S → M → L，top-cell 质量与标签命中比例单调上升，oracle 地板也上升；可从分布中盲取的部分始终很小。下一步由用户决定
- **H14-B 信号可得性诊断（2026-11-30，预登记 docs/phases/P2_H14B_resolution_signal.md §1–8；§9–11 为看到结果后写入的探索增补，运行前写死判定）**。问题：H14-A 的整数格地板（oracle 使 AP_vt 约翻倍）为什么拿不到——ReDHF（NeurIPS 2026，arXiv 2611.07994）对同一 Dome-L 基线只 +0.012 APvt。
  - **B1 合成正控通过**：清洁合成上像素分类器 − 无图像对照 = +0.32/+0.33/+0.32（P2-H14B-B1-HEADVBOX-*），工具能学到 floor/ceil。**B2**：噪声匹配 AI-TOD（SNR 3.19 vs 2.98，P2-H14B-STEP0-SNR-VT-MED）仍 +0.23（P2-H14B-B2-*）。
  - **B3 真实 AI-TOD-v2（<16 px、|p−g|<1）**：holdout 上像素与骨干特征相对对照的 6 个 CI 都含 0（P2-H14B-B3-HO-*）。test 一次性评测：像素 −0.0010/+0.0006/+0.0005（种子 0 的 CI 上界 < 0），**骨干特征 +0.0178/+0.0145/+0.0148，CI 都不含 0**（P2-H14B-B3-TEST-*），但合并准确率只高 0.003–0.006，且 holdout 未出现（holdout/test 不一致，已标注）；B4 的门是 holdout，未触发。
  - **§9 标注噪声扫描（合成，探索）有设计缺陷**：合成预测与图像无关，σ_l=1 px 时仍 +0.12（P2-H14B-JIT-*），不能解释 B3，也不能区分原因。
  - **§10 真实图像正控**：真实预测加已知 N(0,0.5) px 中心位移后，像素预测"标注取整方向"仍等于对照（+0.002/+0.004/+0.005，CI 含 0，P2-H14B-PC-*）。
  - **§11 健全性检查（同一输入，只换目标为与标注无关的"已知位移方向"）**：σ=2 px 像素 0.810 vs 对照 0.497（+0.35）——通路正常；**σ=0.5 px 像素 0.700/0.699/0.697 vs 对照 0.497–0.498，差 +0.21/+0.23/+0.22，CI 都不含 0**（P2-H14B-SS-*）。
  - **结论（holdout，本项目 Dome-S 种子 0 的预测）**：真实 AI-TOD-v2 图像能显示极小目标 0.5 px 的位置变化，但同一图像、同一输入下读不出整数标注的取整方向 → 标注的整数边不随目标在图像中的亚像素位置变化；H14-A 的地板主要由标注而非图像分辨率决定，任何只看图像的方法都拿不到。为何如此（标注者误差、源数据缩放后取整等）**未检验**，记入未决问题。§11 的可观测量含检测器自身误差，结论是"在本检测器预测附近"的可见性。
- 2026-11-23 历史重写：按用户要求，所有提交信息去掉署名行；文件快照（tree）、作者与时间不变，旧哈希→新哈希见 `docs/provenance/commit_map.tsv`。run_card、registry.csv 中的旧哈希通过该表对应；最早 6 个提交原有的 SSH 签名因信息改动而失效、已去除
- VisDrone H4 单种子：NWD AP 0.218 vs 基线 0.233（P2-NWD-VISHOLD-1/3），差的 95% 区间上界 < 0（P2-NWD-VISHOLD-CI-AP-HI；AP_small 同，P2-NWD-VISHOLD-CI-APS-HI）。单种子，不作 H4 判定；H4 推迟（已发表方法，非本项目贡献）
- 2026-11-23 夜间故障：4 个 holdout 比较与 1 个 test 评测并行，64 GB 内存耗尽，3 个比较以 numpy OOM 失败（P1-H8-20261122-224115/224118/224133-s0，退出码 1，保留）；已改为逐个重跑。为避免同样问题，公开权重的 H9 运行改到 Dome-S 种子跑完之后，已启动的第一次尝试被手动终止（P1-H9-20261123-020131-s0，保留）。实测：test 评测进程常驻约 28 GB，诊断进程 ≥ 11 GB；test 上**不得**并行两个评测

### v2 未决问题

| 编号 | 问题 | 何时解决 |
| --- | --- | --- |
| Q-V2-1 | AI-TOD test（14018 张）上 bootstrap 的代价：一次 accumulate 约 70 s（由 holdout 3.5 s/701 张按图像数外推，**未实测**），1000 次 × 2 ≈ 39 h/比较，H12 的 3 种子判定不可行。需实测并优化 accumulate，或预先确定较少的 n_boot 并写明 | H12 之前。2026-11-23：accumulate 向量化 + 自助法只算最后一列（LastMaxDetAccumulator），与原实现逐位相同（单元测试 + holdout 实测）。env-dfine 中 holdout 实测（P2-H12-20261123-134353-s0）：每次重采样 0.35 s（原循环 3.55 s），外推一次 holdout 比较 0.26 h。test 实测（P2-H12-20261123-145620-s0）：每次重采样 8.66 s，外推 1000 次 6.07 h > 6 h → **用 500 次**（3.67 h/个），峰值内存 50.8 GB（P2-H12-COST-TEST-*）。已关闭 |
| Q-V2-2 | 标注噪声是否限制 AP_vt：v1/v2 不独立。不做人工重标（用户 2026-11-22 否决：单人小样本测到的是“重标者与数据集的差异”，混入重标者自身噪声，且不推进核心问题）。改用不需新标注的检验：H10（训练图像拟合）与 H9 中 5 个公开权重的容量趋势（S→M→L 的 very tiny 定位误差是否下降） | H12 之前 |
| Q-V2-3 | AI-TOD v1 标注（`C:/Users/nova/Downloads/AI-TODv1/`）尚未登记到 `data/manifest.yaml`；目前只在运行输出中记录 sha256 | 下次整理数据时 |
| Q-V2-4 | class_prior 设计弱点：先验取自 < 16 px 的 gt、施加于 < 8 px 的预测（P1-H8-CLSPRIOR-VT 已注明）；若需要，按档先验另行预登记，不替换已有结果 | 需要时 |
| Q-V2-5 | H12 的前提与对照：H10 表明短配方在训练图像上也定位不准，公开权重说明标注允许更准 → 一个精修头**可能**学到主检测器欠拟合的部分；但“多训练一会儿”同样可能做到。H12 设计必须包含等算力对照（把精修头的额外 GPU 时间用于继续训练检测器），否则增益无法归因于方法 | 设计已写（`docs/phases/P2_H12_refinement.md`，修订 1 加 feat 臂）。步骤 0c：附录 11 个条目已登记（e906bb2），feat 臂加载骨干用的 7 个入口另登记（verify_manifest 76 项通过）。步骤 1 完成：train_sub 预测 P2-H12-20261123-134300-s0 / 140738-s1 / 143119-s2（退出码 0，EMA 权重，每份约 1.17–1.21 千万个框、约 1.8 GB）。步骤 2 完成：`experiments/h12/` 与 `tests/test_h12.py`（13/13 通过，含 Dome EMA 骨干与完整前向逐元素相同），实现细节写入设计第 8 节；GPU 冒烟只用于检查管线。未写：ctrl 的每 epoch 存档适配层。步骤 3 完成：12 个调参运行（论断 P2-H12-TUNE-*），选定 head c=2 lr=1e-3、box 同 head、feat c=3 lr=1e-3（7b2aaff）；种子 1、2 的训练样本 P2-H12-20261123-191943-s1 / 192045-s2；T_head = 2312 s → ctrl N = 2（设计第 8 节）。ctrl 代码已写并测试（每 epoch 存档适配层、make_cmd --resume/--save-every-epoch、select_ctrl；GPU 冒烟通过，见设计第 8 节）。步骤 4 完成（2026-11-24）：三种子 head/box/feat/ctrl 的 test 预测齐备（均未评测）；ctrl 三个种子 holdout 选模都选 epoch 13（P2-H12-CTRL-SEL-*）；故障：种子 1/2 的 test 预测含 Dome 的类别 id 8（头没见过），refine() 现跳过这类框（设计第 8 节）。步骤 5 完成（2026-11-26）：**H12 被推翻**（见上）。等算力对照的作用得到体现：续训比精修头好 |
| Q-V2-6 | **H12 新颖性（lit-check 2026-11-23）**：RefineBox（arXiv 2307.11828，会议未确认，有代码）已做“冻结 DETR + 轻量框精修网络”，含按 epoch 与按 FLOPs 对齐的对照；区别只在输入（它用骨干特征 ROI Align，H12 用原图像素窗口）、极小目标与对照设计。H12 作为“方法”的新意因此有限。用户选择**差异化**（2026-11-23）：设计修订 1 加入 feat 臂（冻结骨干特征 ROI Align，同网络同训练，单独调参）与判定 (d) head − feat；d 推翻时主张降为“RefineBox 式精修在极小目标上能挽回多少” | 已写入设计 |
| Q-V2-4 | H14-B：为什么 AI-TOD-v2 的整数标注不随目标在图像中的亚像素位置变化（P2-H14B-SS-* vs P2-H14B-PC-*）？候选：标注者误差 ≳ 1 px、源数据（DOTA/xView 等）在原分辨率标注后缩放再取整、标注规范（框外扩）。均**未检验**；§9 扫描因设计缺陷不能回答。另：骨干特征在 test 上的 +0.015（P2-H14B-B3-TEST-FEAT-*）来源未知，holdout 未复现 | 写 H14 论文前；需用户决定是否做 |


**当前阶段（2026-11-27）**：v2 的 P2（H12）已完成，H12 被推翻，P2 关口见 docs/gates/P2.md；下一步 H13 先导（holdout）。以下为 2026-11-21 时的记录：P1 进行中（2026-11-21 用户确认进入）。P0 关口通过（带限制，见 docs/gates/P0.md）。P1 基线：Dome-S 12 epoch 种子 0 在 holdout 上的预测与评测已完成（P1-BASE-HOLDOUT-1..5）；P1 文档写的是 Dome-M，这里按 P0 的决定改用 S。`/lit-check` 尚未执行。P0.7 未完成项：官方协议完整训练与官方 vs 受控对比。执行手册：`docs/GUIDE.md`。 2026-11-22：holdout 调参扫描第 1 轮（4 组 σ_p/Δ）中，物理细化在所有设置下都使 AP75 下降（P1-REFINE-HOLDOUT-1..4，bootstrap 100 次的区间都不含 0）；Δ 越大下降越小（σ_p=1.0：Δ=0 → −6.7，Δ=0.5 → −4.6，Δ=1.0 → −4.1 个 AP75 点）；只有约 25% 的框通过门控，被改动的框边移动中位数约 1.5–1.8 像素（与 prior_std 1.4 同量级）。**这不是对 H2 的判定**：参数未扫完，未做任务 3（用真实 GT 框加抖动的上界实验）。σ_p 在标定中没有被确定（残差准则几乎平坦且落在网格边缘 1.7），Δ 两个半区不稳定（200 张图）。未决：先用任务 3 判断“模型本身是否适用于真实图像”，再决定继续扫参数或走关口 2 的退路。 2026-11-22 任务 3（oracle：真实 GT 框加 1.4 px 抖动，3 个种子，每种子前 200 张图，σ_p=1.0、prior_std=1.4、Δ=0，κ∈{0, 0.25, 0.5, 1.0}）已完成，汇总见 P1-H2-20261122-103521-s0，论断 P1-ORACLE-*（共 49 条）：在 AI-TOD-v2 holdout 与 VisDrone val 上，IoU≥0.75 命中率的跨种子均值在所有 κ、所有尺寸档都没有上升（均值变化 ≤0；AI-TOD κ=1.0 的 very tiny 档有一个种子 +0.001，均值仍为负）；κ 越小（修正越强）下降越大，κ=1.0 时只有 3%–11% 的框通过门控，结果接近“什么都不做”。结论范围：固定常数的高斯 PSF 阶跃边缘 MAP 修正，在这两个真实数据集上、这一组参数下，即使起点是接近正确的框也不能提升命中率；**原因未分离**（候选：GT 标注噪声、真实边缘不符合高斯阶跃、固定 σ_p）；仅 3 个种子、200 张图、调参划分，没有做 bootstrap，也不是关口判定。按 P1 文档“退路”转向：物理项作为训练期辅助损失（P2，参数可学习），用户 2026-11-22 确认；同时开始 VisDrone 上的 H4（NWD 匹配代价）短配方对照（种子 0，NWD 与基线各一次，训练中，用于验证管线，不是 H4 判定）。
**最后更新**：2026-11-27

## P0 进度（本机：Windows 11，RTX 3090，env-dfine = Python 3.11.9 + torch 2.5.1+cu121）

- P0.1 环境：`verify_all.sh` 无失败；`verify_manifest.py --strict` 58 项通过、`verify_baselines.py --strict` 40 项通过；`test_torch_parity.py` 的 `torch_ops`（NWD、PSF 渲染）在本机第一次真正运行并 PASS。`envs/locks/env-dfine.{txt,check.json}` 已提交。
- 修复：`third_party/pins.tsv` 漏了 `NWD`（清单已登记其提交 9775ac2），导致 strict 失败；已补并拉取。Windows 上 `make_cmd.py`、`make_sodad_split_configs.py` 生成反斜杠路径，已改为正斜杠。
- P0.3：Q1 已关闭（见下表）。注意：Dome-DETR 仓库把 `.pyc` 提交进了 git，用 Python 3.11 运行会改写它们并使 `verify_third_party` 失败；已设置用户环境变量 `PYTHONDONTWRITEBYTECODE=1`，若再出现用 `git -C third_party/Dome-DETR checkout -- .` 恢复（只丢弃字节码缓存）。
- P0.4 冒烟训练第一次尝试（P0-H0-20261028-113837-s0）：**实际失败**，log 末尾为 `RuntimeError: use_libuv was requested but PyTorch was build without libuv support`（torch 2.5.1 Windows 版的 torchrun），但 run_card/registry 记成了退出码 0 —— 原因是 `make_cmd.py --exec` 在 Windows 上用 `os.execvp`，不传回子进程退出码。该记录保留不删（规则 8），**不得当作成功的运行引用**。修复：Windows 上改用 `subprocess` 传回真实退出码、把 `env VAR=…` 前缀转成环境变量、默认 `USE_LIBUV=0`；重跑使用新的实验 ID。
- P0.4 冒烟训练 + 测试（**仅管线检查，不是基线**）：Windows 上 `--ngpu 1` 以非分布式单进程运行（无 NCCL；DDP 在默认 gloo 组上失败，见 `make_cmd.py`），与论文的 4 卡配置不同，F3（单卡/多卡）要注意。`total_batch_size=8` 时 GPU 显存顶满（24.2/24.5 GB），约 76 秒/迭代（Windows 溢出到系统内存，推测），已中止（P0-H0-20261028-114238-s0，保留，无 registry 行）；`total_batch_size=2` 时约 1.4–1.9 迭代/秒，1 epoch 约 62 分钟（P0-H0-20261028-132254-s0，退出码 0，holdout AP 0.043）。测试步（P0-H0-20261028-142530-s0）退出码 0，产生 `predictions_test.json`（1.76 GB，11498356 个框）→ Q-EVAL-3 关闭。受控协议的正式实验要求基线与方法全局批大小一致：batch 2 不是配方值，**这些运行不得与其他运行比较**。`metrics.json` 只由 `eval.evaluate` 写入，训练/测试运行没有它是预期行为。
- `eval.evaluate --backend both`（冒烟预测）：**FAIL**（P0-H0-20261028-145122-s0）。两套 precision 不一致，参数一致（areaRng/maxDets 与 AI-TOD 官方相同），NumPy 实现 AP=0.04672。在前 500 张图上的诊断：121200 个 precision 元素中 89 个差 >1e-6（最大 0.014），全部在第 3 类、IoU 0.50/0.55，AP 差 2.5e-6。最初推测是同分排序，**经检验否定**（按官方顺序把所有分数改成互不相同后差异不变）。二分定位到图像 0：真正原因是 AI-TOD-v2 的标注 id 从 0 开始，id 0 是图像 0 的一个 6×7 像素的 ship；faster_coco_eval_aitod 沿用 pycocotools 的做法，用 gt id 记录匹配，id 0 被当成"未匹配"（匹配到它的检测记成误检，它本身记成漏检）。NumPy 实现记的是序号，不受影响。把 gt id 整体 +1 后两者差 ≤ 2.2e-16（图像 0 与前 500 张图）。修复：`run_faster` 在 gt id ≤ 0 时在临时副本里平移 id（数据文件、锁文件、容差 1e-6 都不改），`metrics.json` 的 `faster.gt_id_shift` 记录平移量；回归测试 `test_gt_id_zero`（已确认去掉平移时该数据上差 0.6）。见 Q-EVAL-4。
- 注意：Dome-DETR 训练中自带的评测（faster_coco_eval_aitod）同样会把 id 0 的 gt 记成漏检，所以训练日志里的 AP 略低于 `eval.evaluate`（与 Q-EVAL-1 有关；训练日志的数字本来就不作为证据）。
- P0.5 公开权重评测（官方协议，进行中，驱动脚本顺序跑 8 个权重）：**Dome-M × AI-TOD-v2 通过**。`eval/` 评测（P0-H0-20261028-180929-s0，`--backend both`）AP = 33.97，公开数字 34.0，差 0.03（≤ 0.5）；`precision_equal: true`，`gt_id_shift: 1`，`fail: []`；AP_verytiny 19.15。Dome-DETR 自己打印的 AP 为 0.340（三位小数）、AP50 0.688、AP75 0.294、AP_verytiny 0.191，与 `eval/` 在其精度内一致（Q-EVAL-1：Dome 自带评测会把 id 为 0 的那一个 gt 记成漏检，376121 个框里只差一个，三位小数看不出）。论断 P0-REL-DOMEM-AITOD-1/2。Dome-S 的测试已跑完（P0-H0-20261028-180534-s0，exit 0），评测与其余权重在后台继续。
- 并行实验的 run ID 冲突：同一秒启动的两个 `run.py` 会算出同一个 ID，后者因目录已存在而失败（P0.5 驱动脚本里 Dome-M 的评测因此没有跑成）。`run.py` 已改为目录被占用时顺延一秒，不覆盖；之后的并行运行（如 P0-H0-20261028-183611/183612）验证有效。
- P0.5 Dome 六个公开权重的结果（`eval/`，`--backend both`，precision 全部一致，`fail: []`）：AI-TOD-v2 test：S 32.00（公开 32.1）、M 33.97（34.0）、L 34.70（34.7），三个都在 0.5 AP 以内。论断 P0-REL-DOMES-AITOD-1、P0-REL-DOMEL-AITOD-1（M 见上）。
- VisDrone 的划分问题（P0.5）：第一次在 test-dev（1610 张）上评测，M 29.4 / S 26.8 / L 29.5，与 README 的 38.9 / 35.9 / 39.0 差 9 AP 左右。原因不在评测器：Dome-DETR 自己打印的 AP 与 `eval/` 一致（M：0.294）。README 的数字是官方 val（548 张）上的结果——作者的转换脚本 `tools/dataset/visdrone2coco.py` 只生成 train 与 val，训练日志里的验证集是 `VisDrone2019-DET-val`。因此新增 `scripts/data/subset_coco.py`（按文件名从 trainval 取回 val，id 不变；548 张、40137 个标注，与原始 txt 逐图核对无差异）和 `make_cmd.py` 的 `val` 划分（仅用于复现公开权重），val.json 放在 `$GEOPHYS_DATA/work/visdrone/`。公开权重没有在 val 上训练过（只用 train），所以 val 评测不泄漏。在 val 上：M 38.89（公开 38.9）、L 38.99（39.0）通过；**S 35.32（公开 35.9），差 0.58，超出 0.5 AP，未复现**。Dome 自带评测在同一份预测上也打印 0.353，所以不是 `eval/` 的问题；作者训练日志里 S 的最佳轮（第 118 轮）是 0.3591，最后几轮 0.356–0.357，本机上这个权重只有 0.353。原因未查明（可能的方向：发布的是“converted”权重，转换时可能与训练时的权重不同；或本机与作者环境的数值差异），**没有**换权重或种子去凑。论断 P0-REL-DOMEM/S/L-VISVAL-1（S 为 refutes）；test-dev 上的数字登记为 neutral（P0-REL-DOME*-VISTEST-1，与 README 划分不同，不可比）。
- P0.5 过程中的两个故障：(1) Dome-S 的 VisDrone test-dev 测试死锁（P0-H0-20261028-192218-s0，CPU 为 0，日志为空，占着 GPU 约 2 小时），手动结束后同一命令重跑一切正常，**原因未查明**；驱动脚本现在给每一步加了 90 分钟超时，超时会结束整棵进程树。该目录保留作记录（没有 run_card）。(2) BUTR-S/L 的测试 20 秒就失败（P0-H0-20261028-214208/214227-s0）：`launch_detr.py` 对所有仓库都导入 Dome 适配器，而它的 NWD 匹配器需要 `src.zoo.dome`，BUTR 重建版没有。已改为只容忍这一个缺失的模块（43c5b50），重跑成功，结果见下一条。
- P0.5 BUTR（重建版代码 + 公开权重，AI-TOD-v2 test，`--backend both` 均一致）：S AP 32.68（公开 32.7，差 0.02），L AP 35.74（公开 35.7，差 0.04），都在 0.5 AP 以内；BUTR 自己打印的 AP 也是 0.327 / 0.357。**重建版 BUTR 可用**，主表里 BUTR 的数字可以用本项目 `eval/` 复现的值（仍须标注“重建版”）。论断 P0-REL-BUTRS-AITOD-1、P0-REL-BUTRL-AITOD-1。
- P0.7 计时探针（P0-H0-20261028-224432-s0，Dome-M × AI-TOD-v2 controlled，batch 2，B2 骨干从本地文件加载，训练正常）：每次迭代约 1.06 s（前 1000 次的平均，期间有一个 CPU 评测在并行），最近一次约 1.35 s，最大显存 16.5 GB；一个 epoch 6658 次迭代 ≈ 2.0–2.5 小时。**不是实验结果**，跑到约 1100 次迭代后手动结束，目录保留作记录（无 run_card）。按 `epoches: 160` 估算，一次 Dome-M 完整训练 ≈ 13–17 天，P0.7 要的四次（官方 1 + 受控 3）≈ 7–9 周；batch 2 已占 16.5 GB；batch 8 在 M 上**没有试过**，但 Dome-S 在 batch 8 时已到 24 GB 上限（P0.4），按显存随 batch 近似线性估计 M 放不下。详见 P0.7 的决策（待用户确认）。
- P0.6（单卡与多卡评测）：**不做，用户决定（2026-10-28）**：本项目全部实验只在本机一块 RTX 3090 上运行，不使用多卡。F3（单卡/多卡评测差异）因此不核实，所有数字都是单卡结果；论文中如需引用多卡数字，注明未核实。
- P0.7 决定（2026-10-29，用户授权“选最合适的方案”后按 `P0_baseline.md` 退路执行）：训练资源不足以跑 3 个种子的 M，**P0.7 与后续全部受控对比改用 Dome-S**（P2 同样用 S，不得 M 与 S 混用）。依据：M 约 2.0–2.5 小时/epoch（P0.7 计时探针），160 epochs ≈ 13–17 天/次；S 的 1 epoch 冒烟约 62 分钟（batch 2，P0-H0-20261028-132254-s0），S 的 `epoches` 同为 160（`third_party/Dome-DETR/configs/dome/Dome-S-AITOD.yml:78`），粗估约 7 天/次、四次约 4 周。**这是由冒烟速度外推的估算，不是 S 完整训练的实测**，开跑后用实际迭代速度更新。S 在 batch 8 时已到显存上限（P0.4），仍用 batch 2，全局批大小在基线与方法之间必须一致。S 公开权重已复现（AI-TOD-v2 test 32.00，公开 32.1，论断 P0-REL-DOMES-AITOD-1），官方协议的 S 训练与之比较。P0 退出条件中“Dome-DETR-M 三个种子”相应改为 S，关口报告里写明。M 的公开权重复现结果保留。
- P0.7 短配方第一次运行（2026-11-20，Dome-S × AI-TOD-v2，受控协议，种子 0，batch 4，12 epoch，LR 里程碑 6/9，增强与 stop_epoch 为 8；训练 P0-H0-20261119-214639-s0，退出码 0，用时 9:11:13）。`eval.evaluate --backend both` 的 test 结果（precision 一致，`fail: []`，`gt_id_shift: 1`）：epoch-11 检查点（best_stg2.pth）AP 18.00，AP_verytiny 7.16（P0-SHORT-DOMES-AITOD-1/3，评测 P0-H0-20261120-214659-s0）；epoch-7 检查点（last.pth）AP 13.26（P0-SHORT-DOMES-AITOD-2，评测 P0-H0-20261120-214917-s0）。**短配方的结果，不可与公开数字 32.1 比较；仅一个种子，尚无误差范围。** 训练中 Dome 自带评测的 holdout AP 逐 epoch 为 0.036、0.071、0.090、0.096、0.107、0.122、0.141、0.153、0.179、0.187、0.200、0.212（过程记录，不是证据）。
- **`last.pth` 不是最终模型**（2026-11-20 核实）：Dome-DETR 只在 `epoch < stop_epoch` 时写 `last.pth`（`third_party/Dome-DETR/src/solver/det_solver.py:103`）；本次 `last.pth` 存的 `last_epoch` 为 7，`best_stg2.pth` 为 11。因此 P0.7 文档里“对 last.pth 与 best_stg2.pth 分别测试”在本启动器下比较的是 stop_epoch 之前的检查点与 stage-2 最佳，不是“最终 vs 最佳”。本次 epoch 11 恰好是 holdout 最佳，所以 best_stg2.pth 就是最终 epoch；一般情况下不保证。后续运行只测 best_stg2.pth；官方 160 epoch 配方里 `last.pth` 停在第 107 个 epoch，同理。未决：是否需要保存最终 epoch 检查点（需改启动器，不得改第三方）。
- 耗时实测：短配方训练每 epoch 41–57 分钟（首个 epoch 含启动，之后约 42–45 分钟）；test 步每次约 22 分钟；`eval.evaluate --backend both` 每个预测文件约 45 分钟（两个并行时）。
- P0.7 种子 1（同一短配方，训练 P0-H0-20261121-000405-s1，用时 9:13:01，退出码 0；`best_stg2.pth` 的 `last_epoch` 为 11；测试 P0-H0-20261121-091839-s1；评测 P0-H0-20261121-094401-s1，precision 一致，`fail: []`）：test AP 18.00，AP_verytiny 7.57（P0-SHORT-DOMES-AITOD-4/5）。种子 0 为 AP 18.00、AP_verytiny 7.16（P0-SHORT-DOMES-AITOD-1/3）。两个种子的 AP 几乎相同，AP_verytiny 差 0.4；训练中 holdout AP 种子 1 略高（epoch 11：0.2251 对 0.2119，Dome 自带评测，过程记录），test 上没有这个差异，原因未查。两个种子还不能给出标准差，种子 2 见下一条。
- P0.7 种子 2（同一短配方，训练 P0-H0-20261121-094401-s2，退出码 0；`best_stg2.pth` 的 `last_epoch` 为 11；测试 P0-H0-20261121-202225-s2；评测 P0-H0-20261121-204759-s2，precision 一致，`fail: []`）：test AP 17.78，AP_verytiny 7.81（P0-SHORT-DOMES-AITOD-6/7）。**三个种子的结果（12 epoch 短配方，Dome-S，AI-TOD-v2 test，受控协议）**：AP 18.00 / 18.00 / 17.78，均值 17.92，样本标准差 0.13；AP_verytiny 7.16 / 7.57 / 7.81，均值 7.51，样本标准差 0.33（n=3，标准差本身不稳，仅作量级参考；均值与标准差由三条论断的值直接计算，未单独登记）。**短配方的结果，不可与公开数字 32.1 比较。** 种子 2 的 Dome 自带 holdout AP 在 epoch 11 为 0.2152（过程记录）。
- P0.8 VisDrone 协议差异（Dome-M 公开权重，test-dev 上的同一份预测，`--backend both` 均一致）：dome 协议（忽略区域 + 过滤，P0-H0-20261028-223534-s0）AP 29.41 / AP50 49.59 / AP_small 19.41；clean 协议（无忽略区域，P0-H0-20261028-223701-s0）AP 29.15 / AP50 48.94 / AP_small 18.99；差 0.26 AP（AP50 0.65，AP_small 0.42）。过滤去掉了 24875 个落在忽略区域里的预测（640974 → 616099）。dome 协议的这次重跑与 P0-H0-20261028-201607-s0 逐位相同（评测可重复）。论断 P0-VISPROT-DOME-1、P0-VISPROT-CLEAN-1。只在 test-dev 上做：官方 val 没有 clean 版本。
- 静默失败（2026-10-28，P0.7 计时探针 P0-H0-20261028-224111-s0）：Dome-M 第一次训练时本机没有 HGNetV2-B2 预训练权重，Dome-DETR 的 `hgnetv2.py` 下载后调用 `torch.distributed.barrier()`，本机单卡不初始化进程组，于是抛错；它的异常处理调用不带参数的 `exit()`（hgnetv2.py:554），**退出码为 0**，run.py 把一个根本没训练的运行记成了成功。该运行在 registry 里 exit 0，但**不是结果**，只作记录。修复：`launch_detr.py` 把 train.py 抛出的 0/None 退出一律当失败（两个仓库里正常结束都不会抛 SystemExit；唯一另外的退出是 loss 为 NaN 时的 `sys.exit(1)`），tests/test_launch.py 增加 `test_bare_exit_is_failure`。权重文件已在 `weight/hgnetv2/`（git 忽略）：B0 sha256 70a372e8…f3d1，B2 41272985…22d1，均能用 torch.load 读出；B4（Dome-L）已用新增的 `scripts/baselines/fetch_backbones.py` 下载（URL 只取自锁定提交里的 hgnetv2.py；B0/B2/B4 的 sha256 记在 `docs/gates/backbone_sha256.json`，并各另下一份核对，三个都与本地文件一致）。根因不是“没有进程组”：Windows 单卡不初始化进程组是有意的（torch 的 Windows 版默认进程组只有 CPU 的 gloo，在 CUDA 上包 DDP 会报错，见 make_cmd.py 的注释），真正的缺陷是 Dome-DETR 的下载分支假定了分布式环境；事先把文件下好就不会走到那条分支，启动器的非零退出码是第二道保险。Dome-S 冒烟训练前 B0 的第一次下载很可能也是这样失败过一次（B0 文件时间 11:41，早于 11:42 的第一个记录在案的运行），没有留下运行记录。
- P0.2 数据：数据根目录 `GEOPHYS_DATA=F:/geophys-data`（索引见该目录下 `DATASETS.md`）。AI-TOD-v2 已准备并冻结锁文件：trainval 14018 张 / 376625 框，test 14018 张 / 376121 框，共 28036 张（与 manifest 一致），8 类；train_sub 13317、holdout 701（seed 0）。VisDrone 已准备并冻结锁文件（2026-10-28）：原始标注 `annotations/*.txt` 用 HTTP Range 只从官方 zip 的 Ultralytics 镜像（github.com/ultralytics/assets v0.0.0）中取出（约 43 MB）；核对：8629 张本机图像的 CRC32/大小与 zip 记录一致，用本机 `F:\1qyh\data\VisDrone2019\visdrone2yolo.py` 的算式转换后与已有 YOLO 标签 8629 个文件逐字相同，8 字段、含类别 0 忽略区域（来源与核对记录：`$GEOPHYS_DATA/raw/visdrone/_provenance/`）。dome 协议：trainval 7019 张 / 392155 框，test 1610 张 / 77282 框，10 类；train_sub 6668、holdout 351（seed 0）。clean 协议框数（343205/38759/75102）与本机第三方 COCO 转换版完全一致。本机原有的 VisDrone COCO json（`C:\dataset\…`、`F:\2data\…`）是第三方转换版（无忽略区域），不用作输入。

## 数据集范围决定（用户，2026-10-28）

- **两个主数据集**：AI-TOD-v2（主）、VisDrone。训练与评测都在这两个上做。
- **合成数据（`synthetic_e1`）**：机制基准（已知亚像素真值，检验 GCM/PGBR 机制，H1–H3）。
- **SIRST**：假设检查（物理模型最接近成立的场景，H7）。
- **SODA-D**：实验推迟，数据已就绪（2026-10-28 核对）：`$GEOPHYS_DATA/raw/sodad` 有原图 24828 张（全部 .jpg，平铺在一个 `Images/`）+ 官方格式 train/val/test.json （12383 / 5017 / 7428 张 = 24828，与原图文件一一对应，无缺失、无多余、无重复；抽样 201 张图的尺寸与 json 一致）。标注共 432409 条，其中类别 10 `ignore` 153976 条，其余 278433 条目标，9 类。24828 对应 TPAMI 正式版（manifest 里 arXiv v1 的 24704 不是这一份）。`prepare.sh sodad` 已运行，只生成了切图配置 `work/sodad/configs/split_{train,val,test}.json`（800×800，步长 150，interAreaIgnThr 0.4）；**切图本身未运行**：CFINet 的 `sodad_split.py` 需要 `pycocotools`、`shapely`（env-dfine 里没有；`cv2`、`tqdm` 已有），产物很大，等取消推迟时再装并运行，运行前先估算磁盘。
- 用户没有提到 TinyPerson、IRSTD-1K、NUDT-SIRST：视为不在当前范围，需要时再问，不自行加入。
- 影响：P3 的红外外推（H7）以 SIRST 为准。P2 训练算力按两个数据集估算。
- SIRST 已下载、转换并冻结锁文件（2026-10-28）：来自 github.com/YimianDai/sirst @ 9ad1a3f（文档里固定的提交），`images.zip`/`masks.zip` 去掉 macOS 垃圾文件后放入 `$GEOPHYS_DATA/raw/sirst/`，来源与 zip 哈希见该目录 `PROVENANCE.txt`。427 张图 = trainval 341 + test 86（与官方 `idx_427` 一致，文档 D-IR-6 的实测数），以掩膜 8 连通域为目标：trainval 424 个、test 109 个，1 类，平均边长约 5.9 px。Misc_111 的掩膜尺寸与图像不一致，按 D-IR-4 最近邻缩放（转换时有 WARN）。

## 已完成：P-1 设计与合成预研究（CPU）

- NumPy 参考实现与 11 项单元测试
- 合成数据上的预实验，结论见 `docs/research/claims.yaml`（全部 `scope: synthetic`）
- 47 个第三方提取条目已在锁定提交上核对

## 已完成：P-0.5 管线搭建（CPU，可在本机测试的部分均已测试）

- 数据：规范布局、7 个数据集的准备脚本、基线视图、留出集（`docs/data/DATA_PROTOCOL.md`）；SIRST 已实测转换（341 + 86 = 427 张，533 个目标）；VisDrone 转换与 Dome-DETR、BUTR 原脚本逐条一致
- 评测：`eval/` 与官方 cocoeval.py（cocoapi@8c9bcc3、cocoapi-aitod@44a230a）在随机数据上 precision/recall 逐元素一致（tests/test_eval.py），变异测试能发现 4 类错误
- 基线：`baselines/registry.yaml`，`verify_baselines.py` 逐行核对 40 项（配置存在、公开数字与权重链接在注明行上）
- 训练：`scripts/launch_detr.py`、`scripts/make_cmd.py`、导出评测器 `export_eval.py`（**未运行**，需 GPU）
- 源头核查新增 F20–F24（`docs/research/source_audit.md`），其中 F24（测试集参与选模）导致协议改为受控协议（D-AITOD-3）

## 合成预研究得出的设计变更

1. **几何不再作为锚点提议源，只做中心精化**（H3 已改写）：杂波下几何算子召回率从 0.87（PS-GCM-1）降到 0.06（PS-GCM-2）；关闭对比度检验后召回回到 0.94（PS-GCM-3），但每个 GT 对应 44 个伪峰（PS-GCM-4）。以上均为合成数据。
2. **物理细化改为 MAP + 背景估噪 + 信息量门控**：不加先验的旧设计在强杂波下把 IoU≥0.75 命中率从 0.38（PS-PGBR-1）降到 0.09（PS-PGBR-3）；新设计为 0.38（PS-PGBR-4），无杂波时为 0.99（PS-PGBR-2）。合成数据。
3. **“不劣于输入”不是严格成立的**：种子 1 下降 0.0017（PS-PGBR-6 → PS-PGBR-7，约 600 个框中 1 个）。论文中只能写“3 个种子中最大下降 0.0017”，P1 必须在真实数据上按尺寸档检验。

## 未决问题（必须在对应阶段解决，不得猜测）

| 编号 | 问题 | 何时解决 |
| --- | --- | --- |
| Q1 | **已关闭（2026-10-28）**：`orig_size` 在训练与验证的 targets 中都保留（实验 P0-H0-20261028-113106-s0，`orig_size_present_everywhere: true`；AI-TOD-v2 图像 800×800）。NWD 匹配器可用 | P0.3 | 论断 P0-GATE-Q1-1。
| Q2 | **已关闭（2026-11-21）**：`torch_ops` 的 NWD 与 PSF 渲染通过 `tests/test_torch_parity.py`（P0-GATE-PARITY-1）；启动器 `tests/test_launch.py` 7 项 PASS（P0-GATE-Q2-2），并已驱动全部训练/测试运行；`NWDHungarianMatcher.forward` 已由 `tests/test_adapters.py` 在 CPU 上运行（P0-GATE-Q2-1）。**限制**：该匹配器尚未用于任何训练，仅有单元级检查 | P0 任务 3 |
| Q3 | Dome-DETR 官方 AI-TOD 配置中的数据路径为作者本机路径，需本地配置覆盖 | P0 任务 6 |
| Q4 | `kappa_power`、`prior_std`、σ_p、Δ 只在合成数据上设过值 | P1 任务 1–3 |
| Q5 | IRSTD-1K 图像数公开来源不一致（1000 vs 1001）；SODA-D 不同版本数字不同 | 下载时实测并记录 |
| Q6 | 旧版 mmcv（env-mmdet2、env-mmdet2-old）能否在服务器显卡上编译 | P4 |
| Q7 | Dome-DETR-M 在 AI-TOD-v2 上的论文报告值需从原文读取并给出处 | P0 任务 8 |

### 管线搭建中新增的未决问题

| 编号 | 问题 | 何时解决 |
| --- | --- | --- |
| Q-EVAL-1 | **已关闭（2026-11-21）**：Dome-DETR 测试步日志打印的 AP（3 位小数）与 `eval/` 的 AP 在 5 对实验中全部一致到打印精度，最大差 0.00029（P0-GATE-QEVAL1-1/2）。训练中 holdout 评测会把 id 0 的 gt 记成漏检，其 AP 偏低，不用于证据 | P0.5 |
| Q-EVAL-2 | **已关闭（2026-10-28）**：`envs/locks/env-dfine.check.json` 中 `matches_cocoapi_aitod: true`（faster-coco-eval-aitod 1.0.2；areaRng 为 all/verytiny/tiny/small/medium，maxDets [1,100,1500]） | P0.1 | 论断 P0-GATE-QEVAL2-1。
| Q-EVAL-3 | **已关闭（2026-10-28）**：`export_eval.py` 的覆盖注册生效，测试步产生 `predictions_test.json`（P0-H0-20261028-142530-s0） | P0.4 | 论断 P0-GATE-QEVAL3-1。
| Q-EVAL-4 | `--backend both` 在冒烟预测上失败（P0-H0-20261028-145122-s0）。原因已查明：gt 标注 id 0 被 faster_coco_eval_aitod 当成未匹配（不是同分排序）。已在 `run_faster` 中修复，容差未改。**已关闭（2026-10-28）**：全量重跑 P0-H0-20261028-155255-s0 退出码 0，`precision_equal: true`，`gt_id_shift: 1`，`fail: []` | P0.4 |
| Q-DATA-1 | **已关闭（2026-10-28）**：本机的 SODA-D 原图平铺在一个 `Images/`，不分子目录（24828 张 .jpg 与三个 json 的 file_name 一一对应），不设 `SODAD_PER_SPLIT` | 下载 SODA-D 时 |
| Q-DATA-2 | BasicIRSTD 包内 SIRST-v1 的测试划分是否等于 sirst 官方 idx_427/test.txt | 下载 BasicIRSTD 包时 |
| Q-DATA-3 | **已记录（2026-10-28）**：本机的 v2 标注文件名为 `aitodv2_{trainval,test,train,val}.json`（来自用户 Downloads，与 mmdet-aitod 配置里的 `small_*_v2_2.0.json` 不同名）；图像数（trainval 14018 / test 14018，共 28036）与文件名逐一对应 AI-TOD.zip 内的图像，无缺失无多余。标注内容与官方 v2 是否逐字相同未能核实（无官方哈希） | 下载时 |
| Q-BASE-1 | **已关闭（2026-10-28）**：BUTR 重建版 + 公开权重，S 差 0.02、L 差 0.04 AP（≤ 0.5），重建版可用 | P0.5 |
| Q-BASE-2 | 非 DETR 系基线（mmdet、DQ-DETR、RF-DETR、SDS-Net）导出 COCO 结果文件的方式 | P4 各基线首次运行时 |
| Q-ENV-1 | env-dino、env-mmdet2、env-irstd 中由本项目选择的 Python 版本（官方未写明）是否可用 | 搭建时 |

## 关口记录

| 关口 | 状态 | 报告 |
| --- | --- | --- |
| P0 | **通过（带限制，2026-11-21 第二次）**：第一次未通过，已修复；限制见报告（M 三种子改为 S 12 epoch 三种子；官方 160 epoch 复现未做） | docs/gates/P0.md |
| P1 关口 1（H3）、关口 2（H2） | 未开始 | — |
