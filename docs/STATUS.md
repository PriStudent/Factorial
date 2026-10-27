# 项目状态

**当前阶段**：P0（尚未开始）。需要 GPU 服务器。执行手册：`docs/GUIDE.md`。
**最后更新**：2026-10-27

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
| Q1 | `orig_size` 在 Dome-DETR 的数据变换后是否仍在 targets 中 | P0 任务 5 |
| Q2 | PyTorch 代码（torch_ops、adapters、启动器）从未运行过 | P0 任务 3 |
| Q3 | Dome-DETR 官方 AI-TOD 配置中的数据路径为作者本机路径，需本地配置覆盖 | P0 任务 6 |
| Q4 | `kappa_power`、`prior_std`、σ_p、Δ 只在合成数据上设过值 | P1 任务 1–3 |
| Q5 | IRSTD-1K 图像数公开来源不一致（1000 vs 1001）；SODA-D 不同版本数字不同 | 下载时实测并记录 |
| Q6 | 旧版 mmcv（env-mmdet2、env-mmdet2-old）能否在服务器显卡上编译 | P4 |
| Q7 | Dome-DETR-M 在 AI-TOD-v2 上的论文报告值需从原文读取并给出处 | P0 任务 8 |

### 管线搭建中新增的未决问题

| 编号 | 问题 | 何时解决 |
| --- | --- | --- |
| Q-EVAL-1 | Dome-DETR 自带评测打印的 AP 与 `eval/` 是否一致 | P0.5 |
| Q-EVAL-2 | `faster_coco_eval_aitod.COCOeval_faster` 的默认 areaRng/maxDets 是否等于 cocoapi-aitod 官方（F21） | P0.1（`envs/check_env.py`） |
| Q-EVAL-3 | `export_eval.py` 的同名覆盖注册在真实环境中是否生效（是否产生 predictions_*.json） | P0.4 |
| Q-DATA-1 | SODA-D 原图目录是否按划分分子目录 | 下载 SODA-D 时 |
| Q-DATA-2 | BasicIRSTD 包内 SIRST-v1 的测试划分是否等于 sirst 官方 idx_427/test.txt | 下载 BasicIRSTD 包时 |
| Q-DATA-3 | AI-TOD-v2 标注下载的原始文件名 | 下载时 |
| Q-BASE-1 | BUTR 重建版的参数兼容性（公开权重评测与 README 之差） | P0.5 |
| Q-BASE-2 | 非 DETR 系基线（mmdet、DQ-DETR、RF-DETR、SDS-Net）导出 COCO 结果文件的方式 | P4 各基线首次运行时 |
| Q-ENV-1 | env-dino、env-mmdet2、env-irstd 中由本项目选择的 Python 版本（官方未写明）是否可用 | 搭建时 |

## 关口记录

| 关口 | 状态 | 报告 |
| --- | --- | --- |
| P0 | 未开始 | — |
| P1 关口 1（H3）、关口 2（H2） | 未开始 | — |
