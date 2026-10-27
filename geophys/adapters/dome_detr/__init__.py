"""导入即向 Dome-DETR 的 GLOBAL_CONFIG 注册本项目的组件。

要求：Dome-DETR 仓库根目录已在 sys.path 中（由 scripts/train_dome_geophys.py 负责）。
  - NWDHungarianMatcher：新名字，配置中显式选用
  - export_eval：以原名 force 覆盖 AitodCocoEvaluator / VisdroneCocoEvaluator，
    仅在设置 GEOPHYS_PRED_OUT 时多做“导出预测”，评测数字不变（见该文件头）
"""
from . import export_eval  # noqa: F401
from .matcher_nwd import NWDHungarianMatcher  # noqa: F401
