# P0 管线核对：环境、数据、评测、基线复现（H0）

**目标**：证明后续所有数字可信 —— 数据是对的、评测器是对的、基线能复现、协议差异被量化。P0 不检验任何科学假设（H1–H7）。
**前置**：GPU 服务器；已完成 GUIDE 第 1 节（克隆、`verify_all` 在 CPU 部分全部 PASS）。
**规则**：每一步的数字都经 `scripts/run.py` 产生，并登记 claims（`hypothesis: H0`）。

## 任务（按顺序，前一步不过不做下一步）

### P0.1 环境
```bash
bash scripts/setup_third_party.sh all        # 15 个仓库锁定到 pins.tsv
bash scripts/setup_third_party.sh refs       # 测试真值：cocoapi、cocoapi-aitod
bash envs/env-dfine.sh                       # 写出 envs/locks/env-dfine.txt 与 env-dfine.check.json
conda activate env-dfine && bash scripts/verify_all.sh
```
核对：`test_torch_parity.py` 第一次真正运行且 PASS（Q2）；`verify_manifest.py --strict`、`verify_baselines.py --strict` 全部 PASS。
把 `envs/locks/env-dfine.check.json` 中 `faster_coco_eval_aitod_default` 写进 STATUS 并关闭 Q-EVAL-2：若 `matches_cocoapi_aitod` 为 false，Dome-DETR 自带评测的尺寸档与 AI-TOD 官方不同 —— 这本身是一条发现（登记为 F25），此后所有 AI-TOD 数字只用 `eval/` 的结果。

### P0.2 数据
按 `docs/data/DATA_PROTOCOL.md` 第 4 节准备 `aitodv2`、`visdrone`（P0 只需这两个），然后：
```bash
python scripts/verify_data.py --only aitodv2 && python scripts/verify_data.py --only visdrone
python scripts/verify_data.py --freeze && git add data/manifest.lock.json && git commit -m "data: lock aitodv2, visdrone"
python scripts/data/make_views.py && python scripts/data/make_views.py --check
```
核对：AI-TOD 总图数 28,036；VisDrone trainval + test 8,629；任何不符先写 STATUS。

### P0.3 targets 中的 orig_size（Q1）
```bash
python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "Q1" -- python experiments/p0_check_targets.py \
  --config configs/dome/Dome-M-AITOD-nwdcost.yml --out {out} -u \
  train_dataloader.dataset.img_folder=$GEOPHYS_DATA/coco/aitodv2/images/trainval \
  train_dataloader.dataset.ann_file=$GEOPHYS_DATA/coco/aitodv2/annotations/train_sub.json \
  val_dataloader.dataset.img_folder=$GEOPHYS_DATA/coco/aitodv2/images/trainval \
  val_dataloader.dataset.ann_file=$GEOPHYS_DATA/coco/aitodv2/annotations/holdout.json
```
`orig_size_present_everywhere` 为 false 时，NWD 匹配器（`matcher_nwd.py`）不能用，先修适配层再继续。

### P0.4 冒烟测试（1 个 epoch，只证明管线通，不登记任何数字为结论）
```bash
python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "smoke, 1 epoch" -- python scripts/make_cmd.py \
  --family dome --config third_party/Dome-DETR/configs/dome/Dome-S-AITOD.yml --dataset aitodv2 \
  --mode train --seed 0 --ngpu 1 --epochs 1 --run-dir {run_dir} --exec
python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "smoke test" -- python scripts/make_cmd.py \
  --family dome --config third_party/Dome-DETR/configs/dome/Dome-S-AITOD.yml --dataset aitodv2 \
  --mode test --seed 0 --ckpt outputs/<上一步ID>/ckpt/last.pth --run-dir {run_dir} --exec
```
核对：`outputs/<ID>/predictions_test.json` 存在（导出评测器生效，Q-EVAL-3）；log 中 Dome-DETR 自己打印的 AP 存在。

### P0.5 公开权重评测（官方协议，判断管线是否正确）
```bash
python scripts/baselines/fetch_ckpts.py                     # 只下载 registry.yaml 中登记的链接，记录 sha256
# 对 Dome-DETR S/M/L × {AI-TOD, VisDrone}，BUTR S/L × AI-TOD（重建版，先 reconstruct_butr.sh）各做：
python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "released <名>" -- python scripts/make_cmd.py \
  --family <dome|butr> --config <registry 中的 config> --dataset <aitodv2|visdrone> --mode test --seed 0 \
  --ckpt work/ckpt/<文件名> --run-dir {run_dir} --exec
python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "eval released <名>" -- \
  python -m eval.evaluate --dataset <aitodv2|visdrone> --backend both --pred outputs/<上一步ID>/predictions_test.json --out {out}
```
核对与登记：
- `--backend both` 必须 PASS（两套实现 precision 一致）；同时把 Dome-DETR log 中打印的 AP 与 `eval/` 的 AP 比较（Q-EVAL-1）。
- 与 `registry.yaml` 的 reported 比较：|差| ≤ 0.5 AP 记为“公开权重复现成功”。BUTR 不达标 → 重建版不可用，STATUS 登记，主表改用“论文报告值”并注明。

### P0.6 单卡与多卡评测（核实 F3）
同一权重用 `--ngpu 1` 与 `--ngpu 4` 各评一次，比较 `eval/` 的 AP 与 Dome 自带 AP。登记差值。

### P0.7 训练复现与协议效应（H0 的核心）
Dome-DETR-M × AI-TOD-v2：
- 官方协议 `--protocol official`，种子 0（1 次）
- 受控协议 `--protocol controlled`，种子 0、1、2

每次训练后对 `last.pth` 与 `best_stg2.pth` 分别测试 + `eval.evaluate`。登记：官方协议 best 与公开数字之差；官方协议 vs 受控协议（同种子 0）之差；受控协议 3 种子均值 ± 标准差。这组数字就是后续所有对比的基线，也是“协议审计”附带贡献的证据。

### P0.8 VisDrone 协议差异
对 P0.5 中 Dome-M VisDrone 的同一预测文件：
```bash
python -m eval.evaluate --dataset visdrone --pred <pred> --out {out}                                         # dome 标注 + 忽略过滤
python -m eval.evaluate --dataset visdrone --gt $GEOPHYS_DATA/coco/visdrone/annotations/test_clean.json --pred <pred> --out {out}  # clean，无忽略区域
```
登记差值（说明为什么 BUTR 的 VisDrone 数字与 Dome-DETR 的不可比，D-VIS-2）。

## 产出
`outputs/P0-H0-*`；`envs/locks/env-dfine.*`；`data/manifest.lock.json`；claims（H0）；`docs/gates/P0.md`。

## 退出条件（`/phase-gate P0`）
- [ ] `verify_all.sh`、`verify_manifest.py --strict`、`verify_baselines.py --strict` 全部通过；`test_torch_parity.py` 已真正运行
- [ ] Q1、Q2、Q-EVAL-1、Q-EVAL-2、Q-EVAL-3 已关闭（STATUS 中有证据）
- [ ] `eval.evaluate --backend both` 在至少一个真实预测文件上 PASS
- [ ] Dome-DETR-M 公开权重在本项目评测下与公开数字差 ≤ 0.5 AP，或差异原因已查明并登记
- [ ] 受控协议下 Dome-DETR-M 三个种子的结果已登记（这是 P2 的对照组）
  - **修订（2026-11-21，经用户同意）**：改为 Dome-DETR-S、12 epoch 短配方、三个种子（退路第 2 条 + 用户确认的 12 epoch 缩减；P2 同样用 S 与该短配方）。该条件只表示“短配方对照组已登记”，不代表官方 160 epoch 配方的复现；官方协议完整训练（种子 0）另算 P0.7 的未完成项，不是本关口的条件。

## 退路
- 公开权重复现不达标：先排查（数据版本、标注文件、评测参数、图像尺寸），记录过程；仍不达标则以本项目复现值为基线，在论文中如实说明。
- 训练资源不足以跑 3 个种子的 M：改用 S 做全部受控对比（P2 同样用 S），在 STATUS 记录决定，不得混用。
