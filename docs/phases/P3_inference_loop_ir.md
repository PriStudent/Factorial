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
