# 环境

搭建脚本：`envs/env-dfine.sh`、`envs/env-dino.sh`、`envs/env-mmdet2.sh`、`envs/env-irstd.sh`（每条命令都注明来源 `仓库@提交:文件:行号`；官方未写明而由本项目选择的版本已在脚本中标出，并登记 STATUS Q-ENV-1）。
每个环境搭好后运行 `python envs/check_env.py --env <名>`，把 `envs/locks/<名>.txt`（pip freeze）与 `<名>.check.json` 提交；run.py 的 run_card 另外记录每次运行时的 pip freeze。
所有脚本均**未在本项目环境中运行过**（无 GPU）。

每套技术栈一个独立环境，互不混装。版本号来源写在每行后面；标“待确认”的必须在 GPU 服务器上实测。

| 环境 | 用途 | 依据 | 状态 |
| --- | --- | --- | --- |
| `env-dfine` | Dome-DETR（开发基座）、BUTR、D-FINE、DEIM，以及本项目 `geophys/` | 四个仓库的 requirements.txt 均写 `torch>=2.0.1`；Dome-DETR 另需 `faster-coco-eval-aitod` | 阶段 0 搭建 |
| `env-rfdetr` | RF-DETR | 其 pyproject.toml 写 `torch>=2.2.0` | 阶段 4 再搭 |
| `env-mmdet2` | mmdet-aitod（2.24.1，含 NWD-RKA）、HS-FPN、CFINet（2.26.0） | 各仓库自带的 mmdet/version.py | 阶段 4；旧 mmcv 在新显卡上能否编译**待确认** |
| `env-mmdet2-old` | DyFrDet、mmdet-rfla（均为 2.13.0） | 同上 | 阶段 4，且仅在必须复现时搭建；**待确认** |
| `env-mmdet3` | SFDNet（3.3.0，仓库自带 mmcv-2.1.0 的 cp310 wheel） | 仓库内 mmdetection-3.3.0 目录与 wheel 文件名 | 阶段 4 |
| `env-irstd` | SDS-Net（`torch>=1.9.0`）、BasicIRSTD | pyproject.toml / 仓库代码 | 阶段 3（红外外推） |

`geophys/core_np/` 只依赖 NumPy 与 SciPy，任何环境都能运行预实验。
