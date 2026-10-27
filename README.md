# geophys-det

GeoPhys-Det 研究项目：检验“几何校准 + 物理引导”能否纠正小目标检测中浅层锚定偏差与深层边界抹平，且不引入新误差。

## 从哪里开始

0. **`docs/GUIDE.md`：总执行手册（从克隆到写论文的逐步命令、防幻觉机制总表、项目结构）**
2. `docs/STATUS.md`：当前阶段、未决问题、关口记录
3. `docs/research/PROTOCOL.md`：假设 H0–H7、推翻条件、证据标准、新颖性复核
4. `docs/phases/P0…P4`：每阶段的任务、命令、产出、核对步骤、退出条件、退路
5. `docs/data/DATA_PROTOCOL.md`：数据集、目录、转换、研究决定、评测器对应
6. `baselines/README.md` + `registry.yaml`：基线矩阵、两种协议、复现流程

## 防幻觉机制（全部可执行，`bash scripts/verify_all.sh` 一次运行）

| 风险 | 机制 | 已做的负向测试 |
| --- | --- | --- |
| 凭记忆写第三方路径/函数/行号 | `third_party/extraction_manifest.yaml` + `scripts/verify_manifest.py` 在锁定提交上核对 | 改错一个行号、编造一个函数名 → 两项都报 FAIL |
| 悄悄改第三方代码 | `scripts/verify_third_party.py` 核对 HEAD 与工作区 | — |
| 凭记忆写结果数字 | 结果只能由 `scripts/run.py` 产生（记录命令、提交、依赖、种子、哈希）；数字登记在 `docs/research/claims.yaml`，`scripts/check_claims.py` 从输出文件中重新读取核对 | 手改结果文件 → 哈希不符；台账写错数 → 报 FAIL |
| 在未提交的代码上跑出“结果” | run.py 拒绝在工作区不干净时运行 | 改一行代码后运行 → 被拒绝 |
| 数据版本漂移、下载不全 | `data/manifest.yaml`（公开数字及来源）+ `scripts/verify_data.py` + 锁文件 | 总数与公开数字不符 → FAIL；冻结后改一个框 → FAIL |
| 合成结论被当成真实结论 | 每条论断必须写 `scope` | — |
| 文献状态写错（预印本写成会议） | `docs/research/related_work_log.md` 记录发表状态；`/lit-check` 流程 | — |

## 目录

```
geophys-det/
├── docs/
│   ├── STATUS.md                    当前阶段、设计变更、未决问题、关口记录
│   ├── research/                    PROTOCOL.md、claims.yaml、related_work_log.md
│   ├── phases/                      P0_baseline … P4_port_baselines_paper
│   └── gates/                       关口报告
├── geophys/
│   ├── core_np/                     ✅ NumPy 参考实现：gcm.py、psf.py、metrics.py（11 项测试通过）
│   ├── synth.py                     ✅ 合成亚像素基准
│   ├── torch_ops/                   ⚠ 未运行：psf_render.py、nwd.py
│   └── adapters/dome_detr/          ⚠ 未运行：matcher_nwd.py
├── configs/dome/                    ✅ 只写差异，已用 Dome-DETR 自己的加载器验证
├── experiments/                     pre1（几何锚点质量）、pre2（物理头上界）、registry.csv
├── outputs/<实验ID>/                run_card.json、log.txt、metrics.json（只能由 run.py 写入）
├── data/                            manifest.yaml（来源与公开数字）；raw/ 不进 git
├── eval/                            ○ P0 实现：统一评测器
├── scripts/                         run.py、verify_all.sh、verify_manifest.py、verify_third_party.py、
│                                    verify_data.py、check_claims.py、setup_third_party.sh、train_dome_geophys.py
├── tests/                           test_core_np.py、test_torch_parity.py
├── third_party/                     pins.tsv、extraction_manifest.yaml（47 项已核对）；仓库以 submodule 拉取
└── envs/README.md                   每套技术栈一个环境
```
