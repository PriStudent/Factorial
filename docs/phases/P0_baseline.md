# P0 基座与可信评测（第 1 周）

**目标**：在本项目环境中复现 Dome-DETR，并建立所有后续比较共用的评测器。P0 不验证任何假设，它为后续所有证据提供可信的地基。

## 前置条件
- GPU 服务器；`env-dfine` 环境（`torch>=2.0.1`，见 envs/README.md）
- AI-TOD-v2 已按 data/manifest.yaml 的 layout 放到 `data/raw/`（或设 `GEOPHYS_DATA`）

## 任务
1. 拉取并锁定基座：`bash scripts/setup_third_party.sh`
2. 安装依赖：`pip install -r third_party/Dome-DETR/requirements.txt -r requirements-core.txt pyyaml`
3. 运行 `bash scripts/verify_all.sh`。其中 `test_torch_parity.py` 首次真正执行，必须通过。
4. 数据：运行 `python scripts/verify_data.py`。图像总数若与 28036 不符，先查原因（下载不全、版本不同），把结论写入 STATUS，再人工确认并运行 `--freeze`，提交 `data/manifest.lock.json`。
5. 确认 `orig_size` 进入匹配器（manifest 条目 `dome.data.orig_size`）：在 Dome-DETR 的数据变换之后打印一个 batch 的 `targets[0].keys()`，把输出贴进 STATUS。
6. 写本地数据集配置 `configs/dataset/aitod_local.yml`（只覆盖路径），不改第三方文件。
7. **实现统一评测器 `eval/`**：
   - 输入：COCO 标注 + COCO 结果文件
   - 输出 metrics.json：AP、AP50、AP75、按 Dome-DETR 的 `areaRng` 分档的 AP_vt / AP_t / AP_s / AP_m
   - 另加：不同 IoU 阈值（0.5:0.05:0.95）下的 AP 曲线；按尺寸档的中心误差与尺度误差（调用 `geophys/core_np/metrics.py`）；按图像的配对 bootstrap 置信区间
   - **单元测试**：用 `faster-coco-eval-aitod`（Dome-DETR 的依赖）计算同一结果文件，AP 各项差值 < 1e-3
8. 复现：经 `scripts/run.py` 运行 Dome-DETR-M（AI-TOD-v2），种子 0、1、2，导出验证集预测，用 `eval/` 评测。

## 产出
- `outputs/P0-BASE-*/`：run_card.json、log.txt、metrics.json、预测文件
- `eval/` 及其测试；`data/manifest.lock.json`；STATUS 中的复现结论

## 核对步骤
- `bash scripts/verify_all.sh` 全部通过
- `eval/` 与 faster-coco-eval-aitod 一致性测试通过
- 复现数字登记为 claims（`scope: aitodv2`），`check_claims.py` 通过

## 退出条件（运行 `/phase-gate P0`）
- [ ] 一致性测试通过（PyTorch 与 NumPy；eval 与 faster-coco-eval-aitod）
- [ ] Dome-DETR-M 三个种子的 AP 均值与论文报告值相差 ≤ 0.5（报告值须从论文原文读取并在 STATUS 中给出处）
- [ ] 数据锁文件已提交

## 退路
复现差距 > 0.5 AP：先排查（配置、数据版本、预训练权重、GPU 数与 batch size），在 STATUS 记录排查过程；仍不达标时，后续一律以**本项目复现值**为基线，并在论文中如实说明。
