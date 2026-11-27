"""导入即向 Dome-DETR 的 GLOBAL_CONFIG 注册本项目的组件。

要求：Dome-DETR 仓库根目录已在 sys.path 中（由 scripts/train_dome_geophys.py 负责）。
  - NWDHungarianMatcher：新名字，配置中显式选用
  - export_eval：以原名 force 覆盖 AitodCocoEvaluator / VisdroneCocoEvaluator，
    仅在设置 GEOPHYS_PRED_OUT 时多做“导出预测”，评测数字不变（见该文件头）
  - lattice_export：以原名 force 覆盖 DomePostProcessor；仅在设置 GEOPHYS_LATTICE_EXPORT=1 时附加每条边的整数格概率（H14），否则与原版相同
  - lattice_loss：以原名 force 覆盖 DomeCriterion；lattice_weight 默认 0 时与原版相同（H14 训练期格损失）
  - epoch_ckpt：仅在设置 GEOPHYS_SAVE_EVERY_EPOCH=1 时把 TASKS["detection"] 换成每 epoch 另存检查点的子类（H12 ctrl）
"""
from . import export_eval  # noqa: F401
from . import epoch_ckpt  # noqa: F401
try:
    from .matcher_nwd import NWDHungarianMatcher  # noqa: F401
    from . import lattice_export  # noqa: F401   同样依赖 src.zoo.dome（H14）
    from . import lattice_loss  # noqa: F401     H14：DomeCriterion 同名覆盖，lattice_weight 默认 0 = 原版
except ModuleNotFoundError as e:   # BUTR 重建版的目录是 src/zoo/models，没有 src.zoo.dome；它不用 NWD 匹配，只需要 export_eval
    if e.name != "src.zoo.dome":
        raise
