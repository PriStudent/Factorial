# P1 预实验：用真实数据检验假设能否成立（第 2–3 周）

**目标**：不训练新模型，用 P0 的 Dome-DETR 预测和真实图像，判断 H2、H3、H6 是否值得继续投入。这是整个项目最重要的关口。

## 数据划分（防止用测试集调参）
- 所有参数（`prior_std`、σ_p、Δ、`kappa_power`、门控阈值、分数阈值）只在 **holdout**（trainval 的 5% 留出集）上选择。
  预测来源：P0.7 受控协议的 Dome-DETR-M（种子 0）对 holdout 的预测：`make_cmd.py --mode test --eval-split holdout`
  （输出 `predictions_holdout.json`，`--note "holdout"`），评测用 `python -m eval.evaluate --dataset holdout_aitodv2`。
- 参数选定并提交后，才在 test 上各跑一次，得到关口判定用的数字。run.py 的 `--note` 必须写明 holdout 或 test。

## 任务
1. **测检测器的真实误差分布**（供 H2 先验使用）：用 `eval/` 的定位误差输出，按尺寸档统计 Dome-DETR 匹配框的四条边误差标准差 → 作为 `prior_std`。
2. **标定 σ_p 与 Δ**（H6）：在 trainval 上对 GT 框做物理拟合，网格搜索 σ_p；用 `psf.fit_dilation` 估计 Δ。在 trainval 的两个随机半区上分别估计，检验 Δ 是否稳定。
3. **物理头上界实验**（H2）：
   `python scripts/run.py --phase P1 --hypothesis H2 --seed 0 -- python experiments/pre2_pgbr_oracle.py --coco <test.json> --images <dir> --sigma <σ_p> --jitter <实测> --prior-std <实测> --dilation <Δx> <Δy> --max-images 2000 --out {out}`
   并扫描 `--kappa-power 0 0.25 0.5 1`，各跑 3 个种子。
4. **用检测器的真实预测替代人工扰动**：对 Dome-DETR 的预测框直接做物理细化，再用 `eval/` 评测 AP75 与各尺寸档 AP。（需在 `experiments/` 新增 `pre3_refine_predictions.py`：输入 `predictions_*.json` + 图像目录，调用 `geophys/core_np/psf.refine_boxes`，输出同格式的细化预测文件到 `{run_dir}`；先写单元测试：对合成场景，细化前后的预测经 `eval.np_cocoeval` 评测，与 `experiments/pre2_pgbr_oracle.py` 的结论方向一致。）
   比较：`python -m eval.compare --dataset holdout_aitodv2 --pred-a <细化后> --pred-b <细化前> --metrics AP AP75 AP_verytiny AP_tiny AP_small --out {out}`；附加看 `eval.evaluate` 输出的 `hit_curve`（每档 IoU≥t 命中率）与 `localization`（中心/尺度误差）。
5. **查询中心偏差与背景类型**（H3）：按背景类型分组（先用简单代理：窗口内背景纹理能量的分位数），统计 Dome-DETR 编码器 Top-K 查询中心到最近 GT 中心的距离；比较几何中心精化前后的变化。
6. **几何锚点质量**：`pre1_gcm_anchor_quality.py --coco ...`，记录召回率与每个 GT 的伪峰数，作为“几何不能作为提议源”在真实数据上的证据。
7. 每个阶段开始前执行 `/lit-check`。

## 产出
- `outputs/P1-*`：每个实验的 run_card 与 metrics
- `claims.yaml` 中 H2、H3、H6 的支持或推翻证据
- `docs/gates/P1.md`：关口报告

## 核对步骤
- 所有数字通过 `check_claims.py`
- 任务 3 与任务 4 必须报告**每个尺寸档**，不得只报总体

## 退出条件（`/phase-gate P1`）
- **关口 1（H3）**：几何精化使 Top-K 查询中心误差下降，且在杂波分组中下降更多（bootstrap 95% 置信区间不含 0）
- **关口 2（H2）**：任务 4 中 AP75 提升，且 AP_vt / AP_t / AP_s 均不下降（置信区间下界 ≥ 0）

## 退路
- 关口 1 不过：放弃几何分支，论文聚焦物理头（H2、H6），把几何的负结果写成“适用边界”分析
- 关口 2 不过：物理项只作为训练期辅助损失（P2 中检验），并转向红外数据（PSF 假设更接近成立）
- 两个关口都不过：停止方法开发，转为分析型论文（失效诊断 + 误差下界 + 合成基准），在 STATUS 中记录决定
