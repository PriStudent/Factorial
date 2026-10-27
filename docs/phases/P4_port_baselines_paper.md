# P4 移植、全部基线与写作（第 13–16 周）

## 任务
1. `bash scripts/setup_third_party.sh all`，然后 `python scripts/verify_manifest.py --strict` 必须通过。
2. 移植到 BUTR（`geophys/adapters/butr/`），先阅读 `butr.budget.*` 两个条目，确认查询数机制与物理细化不冲突。
3. 按 `baselines/README.md` 第 3 节的固定流程运行 `baselines/registry.yaml` 中全部 core 与 extended 基线（环境脚本 `envs/*.sh`）。只运行官方配置（训练期验证集改为 holdout），不修改第三方代码。
   - `run_only` 的仓库（DyFrDet、DQ-DETR、FSDETR、BasicIRSTD）不得复制任何代码
   - 复现差距 > 0.5 AP 的，表中标“论文报告值”
4. 所有方法的预测经同一个 `eval/` 评测；主表每个数字对应一个 claims 编号。
5. 写作：`docs/paper/` 中的每个数字必须写成 claims 编号的引用，提交前 `check_claims.py` 通过。
6. 写作前最后一次 `/lit-check`，重点核对 Slim-DETR、SFDNet、BDNet 及新出现的工作。

## 退出条件（`/phase-gate P4`）
- `bash scripts/verify_all.sh` 与 `verify_manifest.py --strict` 全部通过
- 论文中没有任何未登记的数字
