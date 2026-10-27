# geophys-det

GeoPhys-Det 提案的工程骨架：几何校准（GCM）与物理引导边界复原（PGBR），以插件形式接入 Dome-DETR。

## 状态（2026-10-27）

| 部分 | 状态 |
| --- | --- |
| `geophys/core_np/`（NumPy 参考实现） | ✅ 已实现，11 项单元测试在 CPU 上全部通过 |
| `experiments/pre1`、`pre2`（预实验脚本） | ✅ 合成数据上已运行；真实数据需在服务器上运行 |
| `geophys/torch_ops/`、`geophys/adapters/dome_detr/`、`scripts/train_dome_geophys.py` | ⚠ **未运行过**（开发环境无法安装 PyTorch），仅通过语法检查；须先跑 `tests/test_torch_parity.py` |
| `configs/dome/Dome-M-AITOD-nwdcost.yml` | ✅ 已用 Dome-DETR 自己的 YAML 加载器验证 include 与合并结果 |
| `scripts/setup_third_party.sh` | ✅ 已实测拉取并锁定 Dome-DETR |

## 目录

```
geophys-det/
├── geophys/                       # 本项目代码，不依赖任何检测框架的内部实现
│   ├── core_np/                   # NumPy 参考实现（已测试），预实验直接用它
│   │   ├── gcm.py                 # 几何校准：多尺度 LoG、噪声自适应显著性、Hessian 边缘剔除、局部对比度、亚像素抛物线精定位
│   │   ├── psf.py                 # 物理头：解析 PSF 渲染、平面背景、MAP 拟合、背景估噪与空间相关修正、模型选择 + 信息量门控、邻近目标掩膜、标注口径校准
│   │   └── metrics.py             # IoU、NWD（与 mmdet-aitod 公式一致）、命题 4 误差预算、中心/尺度误差、AI-TOD 尺寸档
│   ├── synth.py                   # 合成亚像素基准（超采样独立渲染，用于 E1 与测试）
│   ├── torch_ops/                 # PyTorch 版本（训练用，未运行过）
│   │   ├── psf_render.py          # 可微 PSF 模板与物理损失
│   │   └── nwd.py                 # NWD 相似度（匹配代价用）
│   └── adapters/dome_detr/        # 通过 Dome-DETR 的 register 机制接入，不改第三方代码
│       └── matcher_nwd.py         # NWDHungarianMatcher：匈牙利匹配代价 + NWD 项
├── configs/dome/                  # 继承 Dome-DETR 官方配置，只写差异
├── experiments/
│   ├── pre1_gcm_anchor_quality.py # 预实验 1：锚点召回、中心误差、伪峰率（关口 1）
│   ├── pre2_pgbr_oracle.py        # 预实验 2：物理头上界实验（关口 2 的前置判据）
│   └── registry.csv               # 实验登记表：每次运行一行
├── scripts/
│   ├── setup_third_party.sh       # 按 pins.tsv 拉取并锁定第三方仓库
│   └── train_dome_geophys.py      # 启动器：注册组件后原样调用 Dome-DETR 的 train.py
├── tests/
│   ├── test_core_np.py            # 11 项，CPU 可跑
│   └── test_torch_parity.py       # PyTorch 与 NumPy 数值比对（服务器上首先运行）
├── third_party/pins.tsv           # 15 个第三方仓库的提交锁定、技术栈、角色
└── envs/README.md                 # 每套技术栈一个环境
```

## 快速开始

```bash
pip install -r requirements-core.txt
python tests/test_core_np.py                                   # 预期 11/11 通过
python experiments/pre2_pgbr_oracle.py --synthetic --clutter 25
python experiments/pre1_gcm_anchor_quality.py --synthetic --clutter 20
```

## 已知问题（来自合成实验，见提案文档）

1. GCM 在背景杂波下召回率崩溃（杂波 20：0.94 → 关对比度检验则每个 GT 44 个伪峰）。几何算子不能单独作为锚点来源。
2. 物理拟合若不加先验，会在杂波下让框变差；当前的 MAP + 背景估噪 + 门控（`kappa_power=0.5`）在所有测试条件下不劣于输入，但在中等杂波下收益有限。`kappa_power` 必须在真实验证集上重新选取。
