# 相关工作日志

规则：只登记实际打开过的页面；“状态”写发表状态；“代码”写本项目实际检查过的结果（见 third_party/extraction_manifest.yaml）。
新条目追加在表格末尾，写明登记日期。

| 登记日期 | 工作 | 状态 | 与本项目的关系 | 代码（已检查） | 链接 |
| --- | --- | --- | --- | --- | --- |
| 2026-10-27 | Dome-DETR | ACM MM 2025 | 开发基座；密度图引导查询 | 有，已锁定 2dde3bc | https://arxiv.org/abs/2505.05741 |
| 2026-10-27 | D-FINE | ICLR 2025 | 分布回归来源 | 有，已锁定 956d170 | https://arxiv.org/abs/2410.13842 |
| 2026-10-27 | BUTR | NeurIPS 2026（BUTR@e90f918:README.md:20 “accepted at NeurIPS 2026”；此前误记为 arXiv 预印本，已更正） | 移植目标；AI-TOD-v2 35.7 AP | 有，已锁定 e90f918 | https://arxiv.org/abs/2610.33430 |
| 2026-10-27 | Slim-DETR | ECCV 2026 | 高斯引导查询，与 H3 重叠 | 未找到 | https://eccv.ecva.net/virtual/2026/poster/4625 |
| 2026-10-27 | SFDNet | ECCV 2026（arXiv 注明接收） | 频谱解耦，与“解耦”叙事重叠 | 有，已锁定 7d0dd44 | https://arxiv.org/abs/2606.29029 |
| 2026-10-27 | BDNet | CVPR 2026 | 边缘分支处理边缘模糊 | 未找到 | https://openaccess.thecvf.com/content/CVPR2026/html/Guan_BDNetBio-Inspired_Dual-Backbone_Small_Object_Detection_Network_CVPR_2026_paper.html |
| 2026-10-27 | RF-DETR | ICLR 2026 | 通用实时 DETR 基线 | 有，已锁定 d7d7e4c | https://github.com/roboflow/rf-detr |
| 2026-10-27 | DQ-DETR | ECCV 2024 | 计数式查询 | hoiliu-0801 版有代码；Katie0723 版只有 README | https://arxiv.org/abs/2404.03507 |
| 2026-10-27 | HS-FPN | AAAI 2025 | 高频增强 | 有，已锁定 d7be73e | https://arxiv.org/abs/2412.10116 |
| 2026-10-27 | SET | CVPR 2025 | 背景高频平滑 | 未找到 | https://openaccess.thecvf.com/content/CVPR2025/html/Sun_SET_Spectral_Enhancement_for_Tiny_Object_Detection_CVPR_2025_paper.html |
| 2026-10-27 | DyFrDet | arXiv 预印本（2026-08），会议未确认 | 动态频带抑制 | 有，无许可证，只运行 | https://arxiv.org/abs/2608.02495 |
| 2026-10-27 | FSDC-DETR | arXiv 预印本（2026-07） | 频空协同 | 仓库无代码 | https://arxiv.org/abs/2607.05176 |
| 2026-10-27 | VGTok | arXiv 预印本（2026-08） | 结构张量决定 token 粒度；AI-TOD-v2 37.27 AP（大 ViT） | 仓库为空 | https://arxiv.org/abs/2608.28706 |
| 2026-10-27 | DISTA-Net++ | arXiv 预印本（2026-09） | 红外 PSF + 像素积分成像模型 | 未找到 | https://arxiv.org/pdf/2609.18773 |
| 2026-10-27 | Point-to-Mask | arXiv 预印本（2026-03） | 红外物理驱动掩膜 | 未找到 | https://arxiv.org/html/2603.16257 |
| 2026-10-27 | NWD / NWD-RKA | arXiv 2021 / ISPRS 2022 | 小目标度量与分配 | 有 | https://arxiv.org/abs/2110.13389 |
| 2026-10-27 | RFLA | ECCV 2022 | 高斯感受野分配 | 有 | https://github.com/Chasel-Tsui/mmdet-rfla |
| 2026-10-27 | SDS-Net | arXiv 2025 | 红外浅深双分支 | 有 | https://arxiv.org/abs/2506.06042 |
| 2026-10-27 | FSDETR | IJCNN 2026（FSDETR@5afd5fc:README.md:7；预印本 https://arxiv.org/abs/2604.14884） | 小目标 DETR 基线（可选） | 有，已锁定 5afd5fc；README 无运行说明 | https://github.com/YT3DVision/FSDETR |
| 2026-10-27 | cocoapi-aitod | 评测工具（AI-TOD 官方） | 评测参数真值；tests/test_eval.py 逐元素比对 | 有，44a230a | https://github.com/jwwangchn/cocoapi-aitod |
