# P2-H14A: 极小目标的量化地板（analysis, pre-registered 2026-11-27）

**本节在任何 test 评测之前写入。** 与方法无关：只报告从 H14 工具链（`lattice_export`、`experiments/quant/decode.py`、`experiments/quant/lattice_decode.py`、`experiments/quant/rounding_acc.py`、`experiments/quant/oracle_decode.py`、`eval.evaluate`、`eval.compare`）读出的数字。规模档：ai-tod-v2 官方（verytiny < 8 px、tiny 8–16、small 16–32、medium 32+）。

## 1 研究问题（不是假设）

对于 AI-TOD-v2 这种整数像素标注：
- A1：当前 very tiny AP 距离“每条边选对整数”这个上界有多远？
- A2：不用 gt 的解码能把差距关闭多少？
- A3：决定这个差距的信号在检测器自身的边分布里存在多少？（label accuracy、top-cell mass）
- A4：A3 随训练充分度 / 模型容量 / gt 尺寸如何变化？

## 2 报告的数字（test，单次评测）

全部走 `python -m eval.evaluate`、`eval.compare`（按图像配对 bootstrap，500 次重采样，种子 0）。所有预测必须用 `--lattice-export` 产生（原 bbox 字节相同已核对：holdout 上 max |mean − box| < 0.0003 px）。

| id | 预测来源 | 处理 | 指标 |
|---|---|---|---|
| CEIL-OURS-S0 | 本项目 Dome-S 种子 0 H13 e19 test 预测（新：lattice_export 跑一次） | raw | AP、AP_vt、AP75 |
| CEIL-OURS-S1 | 本项目 Dome-S 种子 1 H13 e19 test | raw | AP、AP_vt、AP75 |
| CEIL-OURS-S2 | 同 s2 | raw | AP、AP_vt、AP75 |
| CEIL-REL-DOMES | 公开 Dome-S（官方协议权重）test | raw | AP、AP_vt、AP75 |
| CEIL-REL-DOMEM | 公开 Dome-M | raw | 同上 |
| CEIL-REL-DOMEL | 公开 Dome-L | raw | 同上 |
| DECODE-\* | 以上 6 个预测 | `lattice_decode.py tau=0`（最有把握的一次性解码；bayes 是 holdout 候选，若 holdout 明显更好，才上 test） | 同上 |
| ORACLE-PE-\* | 以上 6 个预测 | `oracle_decode.oracle_choose`（每边 floor/ceil/keep，用 gt） | 同上 |
| DIAG-\* | 以上 6 个预测 | `rounding_acc.summarize` + `lattice_decode.accuracy` | label acc、top-cell mass，总 + 分档 |

仅报告 `delta` 与 95% CI，不写“推翻 / 支持”；没有预登记的方法。额外一次比较（CEIL vs DECODE，CEIL vs ORACLE-PE，blind vs oracle）给出 CI。

## 3 预先排除的操作

- 不得基于 test 结果选择 `tau` 或 bayes 参数（在 holdout 上选，然后 test 一次性评）。
- 不得增加新的解码器族。若 holdout 上 `cell(tau=0)` 比 `bayes`/`round` 明显差，仍在 test 上评 `bayes` / `round`，但不做组合或选优。
- 不得改第三方代码；lattice_export / lattice_decode / rounding_acc 代码本次不改。

## 4 新颖性复核

lit-check（在任何 test 评测之前）：
- "quantization ceiling" / "integer label AP upper bound" / "coordinate-quantization small object detection" / "sub-pixel localization AP bound" / "annotation rounding AP"
- CVPRW 2022（Murrugarra-Llerena 等）— 已连续失败 (403)。再试一次；仍失败则在 related_work_log.md 留"未确认，403，不引用"。
- UGS、ZoomDet、RefineBox — 已登记，低重叠。

## 5 完成标准

- 所有数字进入 `claims.yaml`，`check_claims.py` 通过。
- STATUS、PROTOCOL 的 H14 行更新。
- related_work_log.md 更新。

## 6 退路

若 lit-check 发现"量化地板"与整数标注 AP 上界已被 Murrugarra-Llerena 或其他开源工作做过且结论相同：降为"在 AI-TOD-v2 / Dome 上复现与扩展"，不作主贡献。
