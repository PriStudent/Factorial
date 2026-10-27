"""导入即向 Dome-DETR 的 GLOBAL_CONFIG 注册本项目的组件。

要求：Dome-DETR 仓库根目录已在 sys.path 中（由 scripts/train_dome_geophys.py 负责）。
"""
from .matcher_nwd import NWDHungarianMatcher  # noqa: F401
