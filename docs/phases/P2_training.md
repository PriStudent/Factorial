# P2 训练期改动（第 4–8 周）

**目标**：把通过 P1 关口的组件逐项加入 Dome-DETR 训练，每项单独消融（H4、H2 训练期版本、H3）。

## 前置条件
P1 关口报告已提交，且记录了哪些组件继续、哪些放弃。

## 任务（每项都是独立实验，3 个种子）
1. **NWD 匹配代价（H4）**：配置 `configs/dome/Dome-M-AITOD-nwdcost.yml`（已写好），启动器 `scripts/train_dome_geophys.py`。扫描 `cost_nwd ∈ {1, 2, 4}`，只在验证集上选值。
2. **物理辅助损失**：新增 `geophys/adapters/dome_detr/criterion_phys.py`，继承 `DomeCriterion`（manifest 条目 `dome.criterion.class`），在 `loss_map`（`dome.criterion.loss_map`）中注册 `phys`。原图窗口来自 `encoder_out["img_inputs"]`（`dome.decoder.img_inputs`），需经启动器把它传到 criterion。只对 IoU 已 > 0.3 的匹配对施加，权重从 0 逐步升高。
3. **几何中心精化（仅当关口 1 通过）**：新增 `query_refine.py`，在 `_get_decoder_input`（`dome.decoder.get_decoder_input`）之后修正 Top-K 查询的中心；只改中心，不增删查询。

## 每个新文件必须满足
- 有对应的 NumPy 参考实现或已有参考，并写一致性测试
- 引用的第三方位置全部在 extraction_manifest.yaml 中，且 `verify_manifest.py` 通过
- 不修改 third_party（`verify_third_party.py` 通过）

## 产出
- `outputs/P2-H4-*`、`outputs/P2-H2-*`、`outputs/P2-H3-*`
- 消融表（每行一个 claims 编号）

## 退出条件（`/phase-gate P2`）
- 每个组件：3 个种子的配对 bootstrap 置信区间判定提升或无效，并登记
- 组合模型的 AP_vt 与 AP75 不低于最好的单组件

## 退路
无效组件从主方法中移除，作为负结果保留在附录。
