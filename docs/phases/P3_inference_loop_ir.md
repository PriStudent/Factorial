# P3 推理期细化、闭环与红外外推（第 9–12 周）

## 任务
1. **推理期物理细化（H2）**：对 Top-N 预测做 MAP 细化（`kappa_power` 用 P1 选定值），报告 FPS 与 GFLOPs 变化。
2. **闭环（H5）**：每个解码层的物理残差回传到下一层的查询；对照组为单向前馈。保护机制：只接受使残差下降的更新、限制移动半径、限制迭代次数。
3. **分布似然融合**：物理似然在 D-FINE 分布的 bin 上重加权（`dome.decoder.integral`、`dome.utils.weighting_function`）。
4. **背景与噪声鲁棒性（E7）**：`eval.evaluate` 输出的 `error_breakdown`（正确/重复/定位错误/背景/漏检，分数阈值在 holdout 上选定）；逐级加噪、JPEG、模糊下的性能曲线；每个防护机制单独开关。
5. **定位与 IoU 分析（E8）**：分尺寸档的 IoU 阈值曲线、中心/尺度误差、Δ 校准有无的对比、误差分解。
6. **红外外推（H7）**：SIRST（文献中常称 NUAA-SIRST）、IRSTD-1K（真实）+ NUDT-SIRST（合成对照）。本方法输出框，评测用 `python -m eval.evaluate --dataset sirst|irstd1k|nudt_sirst`：框 AP（AI-TOD 尺寸档）+ Pd（3 像素质心规则，D-IR-7）+ 每图误检数。像素级 Fa 不适用于框，不报告。
   对照：SDS-Net（env-irstd）输出掩膜 → 按 D-IR-1 取 8 连通域外接框、分数取域内最大概率 → 同一评测器（转换脚本在第一次运行时编写并测试，登记到 `baselines/registry.yaml`）。

## 退出条件（`/phase-gate P3`）
- E7：所有新模块使纯背景误检数不增加（置信区间上界 ≤ 0）
- H5、H7 各自有支持或推翻的登记

## 退路
闭环无效则保留单向版本；红外无效则如实报告并分析原因。

---

# P3（v2）计划：very tiny 定位（2026-12-03 用户批准；**下列规则在任何 P3 运行前写入**）

上文第 1–5 项是 v1 计划，依赖已在真实数据上推翻的物理细化（PROTOCOL 第 0 节），不执行；保留原文。红外外推暂缓。

**目标（门槛，运行前固定）**：AI-TOD-v2 test 上，方法相对**等算力续训对照**的 AP_verytiny ≥ +0.02，3 个种子按图像配对 bootstrap 95% 区间下界 > 0，且纯背景误检数不增加（原 E7 条件：区间上界 ≤ 0）。达不到不得称为达标。门槛是项目自定的，不保证可达。

## P3-1 诊断：H9 在 VisDrone 上是否成立（H7；不训练）
- 预测：已发布 Dome-S/M/L-VisDrone 权重的 test-dev 预测（`P0-H0-20261028-213300-s0`、`-191650-s0`、`-213749-s0`；官方协议，测试集参与过选模；每种大小只有一个模型）。
- 变体：`experiments/diag_size_center.py --params visdrone --variants original oracle_size oracle_center oracle_both`（oracle 用 gt，只用于分解误差）。
- 评测：`eval.evaluate --dataset visdrone_sizebands`（忽略区域过滤与 maxDets 同 visdrone；尺寸档用 AI-TOD 的）。
- 判定（与 H9 相同，对 AP_verytiny）：**支持**：三个权重都满足 oracle_both ≥ 2 × original，且 max(oracle_center, oracle_size) 的增益 ≤ 1/3 × oracle_both 的增益；**推翻**：任一权重 oracle_both < 2 × original，或 max 增益 > 1/2 × oracle_both 增益；其间记**部分支持**。
- 作用域：单模型点估计，无区间，描述性结论。

## P3-2 缺口：读最接近的定位方法（与 P3-1 并行；不用 GPU）
打开原文，登记到 related_work_log.md；列出各自解决了什么、留下什么。**候选方法若已发表，停止并报告用户。**

## P3-3 门（H15；P3-2 完成后）
- 候选：在冻结 Dome-S 上对 < 16 px 预测框做像素精修的头，**保留位置信息**（不做全局平均池化）。结构与训练细节须在任何训练前另写设计增补并提交。
- holdout，种子 0。指标：与 gt（边长 < 16 px、IoU ≥ 0.1 匹配）的预测框**中心误差**均值（px），按框配对、按图像整群 bootstrap。
- 通过：精修头相对 (a) 原框、(b) 无图像对照（同一网络，图像置零）、(c) 等算力续训对照，中心误差之差的 95% 区间上界都 < 0。
- 任一不满足 → **停止方法路线**，报告用户；未经批准不换指标、不加变体。

## P3-4 确认（仅当 P3-3 通过）
种子 0、1、2；参数提交后 test 评一次；按上面的目标判定。

## P3-5 迁移
在 VisDrone 上重复，无论结果如何都登记。
