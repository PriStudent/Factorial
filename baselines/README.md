# 基线

机器可读的登记表是 `registry.yaml`，用 `python scripts/verify_baselines.py` 核对（配置文件在锁定提交上存在；公开数字与权重链接确实出现在注明的 `文件:行号`）。本文件说明怎样用这些基线，以及什么样的结果可以进论文。

## 1. 对比矩阵

| 基线 | 仓库@提交 | 环境 | AI-TOD-v2 | VisDrone | SODA-D | 红外 | 层级 | 可比的公开数字 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dome-DETR S/M/L | Dome-DETR@2dde3bc | env-dfine | ✔（有公开权重） | ✔（有公开权重） | — | — | core | AP 32.1/34.0/34.7（README.md:50-52）；VisDrone 35.9/38.9/39.0（README.md:53-55）。官方协议：测试集参与选模（F24） |
| BUTR S/M/L（重建版） | BUTR@e90f918 + Dome src/data | env-dfine | ✔（S、L 有公开权重） | ✘（D-VIS-2） | — | — | core | AP 32.7/34.6/35.7（README.md:30-32），只用于核对重建是否成功 |
| DQ-DETR | DQ-DETR@c524679 | env-dino | ✔ | — | — | — | core | AP 30.5（README.md:53，36 epoch） |
| NWD-RKA（Faster R-CNN） | mmdet-aitod@e3e5671 | env-mmdet2 | ✔ | — | — | — | core | 23.4（DQ-DETR README.md:50 转载，仅参考） |
| D-FINE-M / DEIM-M（小目标配置） | BUTR@e90f918 配置 | env-dfine | ✔ | — | — | — | extended | 无（BUTR README 中的是 COCO 数字） |
| HS-FPN | HS-FPN@d7be73e | env-mmdet2 | ✔（v2 重训，F5） | — | — | — | extended | 无（官方为 v1） |
| RF-DETR-M | rf-detr@d7d7e4c | env-rfdetr | ✔ | — | — | — | extended | 无 |
| CFINet | CFINet@45af342 | env-mmdet2-cfinet | — | — | ✔ | — | extended | SODA-D AP 30.7（README.md:77） |
| SDS-Net | SDS-Net@d239618 | env-irstd | — | — | — | ✔（掩膜→框） | extended | 无（分割指标不可比） |
| RFLA（DetectoRS） | mmdet-rfla@198977b | env-mmdet2-old | ✔ | — | — | — | optional | 25.7（README.md:60） |
| DyFrDet | DyFrDet@057a787 | env-mmdet2-old | ✔（v2 数据配置） | — | — | — | optional | 无（官方为 v1，F6） |
| SFDNet、FSDETR | — | — | blocked | — | — | — | optional | 运行方式未确认 |

层级含义：core = 主表必须有；extended = 投稿前完成；optional = 资源允许时做。主表的最低要求：Dome-DETR-M、BUTR-M（重建版）、DQ-DETR、NWD-RKA，各 3 个种子，全部在受控协议下。

## 2. 两种协议（每个数字都必须标注是哪一种）

| 协议 | 训练期验证集 | 用途 | 标注 |
| --- | --- | --- | --- |
| official | test | 只用于 P0 复现公开数字，判断管线是否正确 | “官方协议” |
| controlled | trainval 的 5% 留出集（D-AITOD-3） | 本方法与所有基线的对比、全部消融 | 默认，不另标 |

理由：Dome-DETR 训练中会重新加载验证集上最好的权重继续训练（F24），在官方协议下测试集信息进入了训练过程。

## 3. 每个基线的固定流程

1. **核对登记**：`python scripts/verify_baselines.py`（第三方仓库须已按 pins.tsv 拉取）。
2. **公开权重评测**（若有）：官方协议下用 README 中的权重评测，与公开数字比较，|差| ≤ 0.5 AP 视为管线正确。DETR 系：
   ```bash
   python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "released ckpt, test" -- \
     python scripts/make_cmd.py --family dome --config third_party/Dome-DETR/configs/dome/Dome-M-AITOD.yml \
     --dataset aitodv2 --mode test --seed 0 --ckpt work/ckpt/aitod-m-best.pth --run-dir {run_dir} --exec
   python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "eval released" -- \
     python -m eval.evaluate --dataset aitodv2 --backend both --pred outputs/<上一步ID>/predictions_test.json --out {out}
   ```
3. **受控协议训练**：种子 0、1、2，`--protocol controlled`（make_cmd 默认）。训练命令与本方法完全相同，只换 `--config`。
4. **测试**：`--mode test`，分别对 `last.pth` 与 `best_stg2.pth` 各评一次（两个都登记，论文主表用 `last.pth`）。
5. **统一评测**：`python -m eval.evaluate`（AI-TOD、VisDrone、红外）；SODA-D、TinyPerson 用官方工具（DATA_PROTOCOL 第 5 节）。
6. **登记**：`/claim`，`scope` 写数据集名，`evidence` 写实验 ID，statement 写明协议与权重（last / best）。
7. **复现失败**：|差| > 0.5 AP 时，在 STATUS 写排查记录；不得换种子直到“成功”；表中如实标注。

非 DETR 系基线（mmdet、DQ-DETR、RF-DETR、SDS-Net）用各自官方命令（`registry.yaml` 的 `reproduce` 字段，均有出处），通过 `scripts/run.py` 运行；训练期验证集同样改为留出集（用 `data/views.yaml` 的视图 + 该仓库配置的路径覆盖）；输出的检测结果转成 COCO 结果 JSON 后用 `eval/` 评测。每个仓库导出结果的方式在第一次运行时确认并写进 `registry.yaml` 的该条目（未确认前不得声称可比）。

## 4. BUTR 重建

```bash
bash scripts/baselines/reconstruct_butr.sh          # 生成 work/butr_rebuilt/ 与 RECONSTRUCTED.json
```
脚本会检查：两个仓库都在锁定提交；BUTR 确实缺 `src/data`（若已修复则报错停止）；BUTR 配置用到的数据类组件在 Dome 的 `src/data` 中都有定义（本机实测：15 个，全部找到）。参数兼容性只能在 GPU 上用公开权重评测确认。之后用 `make_cmd.py --family butr`。
