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
| 2026-11-21 | Noise-Robust Tiny Object Localization with Flows (TOLF, Sun, Yang, Chen 等) | arXiv 预印本（2026-01-02，页面未写会议；只读了摘要页） | 标注噪声下的小目标定位，训练期流模型不确定性加权；与 H6（标注框偏差）问题意识相关，机制不同（无 PSF、无校准 Δ）；重叠程度：低 | 页面无代码链接 | https://arxiv.org/abs/2601.00617 |
| 2026-11-21 | CLSC DETR（Junyan Lin；alphaXiv 全文） | arXiv 预印本（2026-08-20，未写会议） | 跨层几何支持（框 IoU）对候选重排；与 H3“几何证据”仅名称相近：证据是框重叠而非图像梯度，用于重排而非查询中心精化；重叠程度：低–中，P2 前需读全文 | 全文中未见代码链接 | https://www.alphaxiv.org/abs/2608.21457.md |
| 2026-11-21 | iDETR: Implicit DETR for Tiny Object Detection（Cai 等） | NeurIPS 2026 poster（页面：Dec 8, 2026；只读了海报页摘要） | 隐式神经表示的亚像素查询 + 质心引导查询初始化（CGQI）；与 H3 的“查询初始化”及“亚像素”叙事可能重叠，但页面没写 CGQI 的证据来源，**未能判定**；重叠程度：未确认，需读全文 | 页面有 https://github.com/AnoK3111/iDETR（未克隆检查，状态：未检查） | https://neurips.cc/virtual/2026/poster/151442 |
| 2026-11-21 | Breaking Self-Attention Failure: Rethinking Query Initialization for Infrared Small Target Detection（SEF-DETR，Liu, Meng, Dai 等） | arXiv 预印本（2026-01-06，v2 2026-08-03，未写会议；只读了摘要页） | 红外小目标：局部傅里叶谱密度图引导查询复检与重排；非语义（频域）证据用于查询，与 H3 的“非语义证据”思路相近，但证据为频谱而非几何梯度、任务为 IRSTD；重叠程度：低–中 | 页面无代码链接 | https://arxiv.org/abs/2601.02837 |
| 2026-11-21 | D³R-DETR（Wen, Yang, Bao 等） | arXiv 预印本（2026-01-06，注明已投 IEEE，未写会议；只读了摘要页） | 空-频双域密度精化，AI-TOD-v2 上评测；与 Dome-DETR 的密度思路同类，与 H2/H3 无明显重叠 | 页面无代码链接 | https://arxiv.org/abs/2601.02747 |
| 2026-11-22 | TOLF 更新（同 2601.00617；读了 HTML 全文 v1 的引言） | HTML 页面写 “Journal: Pattern Recognition”（期刊；卷期未读到） | 噪声注入**只对中心**加高斯扰动（σ∈{1,2,3} px，引言原文），在 AI-TOD 上分析；未见中心/尺寸分开的分析（此点来自对全文的自动摘要，未逐句核对）。与 H8 的关系：H8 问的是尺寸维度，TOLF 未覆盖；重叠程度：低 | 页面无代码链接 | https://arxiv.org/html/2601.00617v1 |
| 2026-11-22 | TIDE: A General Toolbox for Identifying Object Detection Errors（Bolya, Foley, Hays 等） | arXiv 预印本（2020-08，页面未写会议） | 通用误差分解，有按面积 5 档的分析，但定位误差是单一类别，**不分中心与尺度**；H8 的分解是它没有覆盖的维度；重叠程度：中（方法学相近，维度不同） | 有（https://dbolya.github.io/tide/，未克隆） | https://arxiv.org/abs/2008.08115 |
| 2026-11-22 | The position and resolvability of blended point sources（Penoyre） | arXiv 预印本（2025-12，astro-ph，未写期刊） | 天文：高斯 PSF 下的可分辨性；摘要未直接写“小于 PSF 的源尺寸不可测”，只读了摘要。H8 理论部分（尺寸–亮度简并）的背景，不能当作直接引证 | 页面无代码链接 | https://arxiv.org/abs/2512.05047 |
| 2026-11-22 | iDETR 更新（同 151442，只读了海报页摘要） | NeurIPS 2026 poster | 摘要中“亚像素”是对 iAttn 而言（“precise sub-pixel querying”），CGQI 的证据来源未写；**无尺寸估计的论断**；与 H8 重叠：低（未读全文） | 摘要给出 https://github.com/AnoK3111/iDETR（未克隆检查） | https://neurips.cc/virtual/2026/poster/151442 |
| 2026-11-22 | 未能打开（不登记内容，仅记尝试）：Murrugarra-Llerena 等 “Can we trust bounding box annotations for object detection?”（CVPRW 2022 PDF，HTTP 403）；GSDet（ResearchGate，HTTP 403） | 未确认 | 待用其他来源打开后登记；在打开前不得引用 | — | — |
| 2026-11-21 | Expand to Detect: Enlarging Bounding Box Annotations for Small Object Detection（Ugur, Ekenel） | DSP 2025（国际数字信号处理会议，2025-06，DOI 10.1109/DSP65409.2025.11075181） | 训练时放大小目标标注框；与 H6“标注框相对物理边界系统外扩”问题意识相关，但页面没有写物理校准或放大规则；重叠程度：低–中 | 页面无代码链接 | https://research.itu.edu.tr/en/publications/expand-to-detect-enlarging-bounding-box-annotations-for-small-obj/ |
| 2026-11-23 | Enhancing Your Trained DETRs with Box Refinement（RefineBox；Chen, Chen, Sun, Chen, Wang, Cheng） | arXiv 预印本（2023-07-21，只有 v1；abs 页无 Comments/Journal-ref，会议**未确认**） | **与 H12 实质重叠（机制）**：冻结已训练的 DETR 类检测器，只训练轻量精修网络（FPN + 级联 Refiner：对预测框在**检测器骨干特征**上 ROI Align → 残差模块 → MLP，预测框增量；GIoU + L1）。COCO、LVIS；COCO APs +0.8 至 +4.0。已有按总 epoch 对齐的对照（Cond-DETR 108 epoch vs 50+12，读到的表 4c）与按参数/FLOPs 对齐的对照（表 4b）。**不同**：输入是骨干特征而非原图像素；没有极小目标数据集（AI-TOD/VisDrone/DOTA 未出现）；没有无像素对照、没有定位误差分解。HTML 后半部分只读到摘要式转述，表号与部分数字未逐字核实 | 有代码：浅克隆 0a9feb7（2023-07-26），72 个 .py，含 rb_detr/rb_dab_detr/rb_conditional_detr/rb_dn_detr/rb_group_detr；基于 detrex/detectron2；Apache-2.0 | https://arxiv.org/abs/2307.11828 |
| 2026-11-23 | Reviving the Discarded High-Resolution Feature for Transformer-Based Tiny Object Detection（ReDHF；Wang, Wu, Cao, Li, Wang） | arXiv 预印本（2026-11-05），abs 页 Comments：“Accepted at NeurIPS 2026” | 与 H12 目标部分重叠（把最高分辨率特征 C1 引入 DETR 类检测器，训练期改结构；框精修留给解码器，**无**独立精修阶段）。基线含 Dome-DETR-S/M/L；摘要：AI-TOD-v2 最多 +1.4 AP；APvt 增益（来自 HTML 中段的转述，未逐字核实）约 +1.2 至 +1.8；未见中心/尺寸分解或定位上界分析。摘要 +1.4 AP 与正文 35.7 AP 行的增益不一致，待核 | 未找到公开链接（清单称代码在补充材料） | https://arxiv.org/abs/2611.07994 |
| 2026-11-23 | 未能打开（不登记内容，仅记尝试）：“Differentiable Resolution Allocation for Tiny Object Detection in UAV Imagery”（Sensors，doi 10.3390/s26196157）：PMC 页面为人机验证，MDPI 页面 403。检索摘要称其高分辨率头修正定位误差——**未读原文，不得引用** | 未确认 | 可能与 H12 重叠 | 未检查 | https://doi.org/10.3390/s26196157 |
| 2026-11-27 | Uncertainty-Aware Gradient Stabilization for Small Object Detection（UGS；Sun, Li, Yang, Cao, Zhang） | arXiv 预印本（v1 2023-03-03，v2 2025-07-10；abs 页无 Comments/Journal-ref，会议**未确认**） | 与 H14 部分相关：把回归目标量化为离散区间做分类（3.2.1 节），但区间建在**锚框归一化的偏移/对数尺度**上，不是标注的像素格；解码取期望（Σ p_i y_i），不针对 AP；未见整数标注或 IoU 上限的讨论；数据集 VisDrone、SODA-A、COCO、VOC，无 AI-TOD。只逐字读了摘要与第 1–3 节、第 4.1–4.4 节；重叠程度：低–中 | 页面无代码链接 | https://arxiv.org/abs/2303.01803 |
| 2026-11-27 | Adaptive Image Zoom-in with Bounding Box Transformation for UAV Object Detection（ZoomDet；Wang, Lin, Tang 等） | arXiv（v2 2026-02-12），Comments：“accepted by ISPRS Journal of Photogrammetry and Remote Sensing”（期刊） | 与 H14 无实质重叠：图像放大 + 框坐标变换；连续偏移回归，无像素格分布、无期望 IoU/AP 解码；数据集 VisDrone、UAVDT、SeaDronesSee。只逐字读了摘要与第 1–3.3 节前半 | 摘要给出 https://github.com/twangnh/zoomdet_code（未克隆检查） | https://arxiv.org/abs/2602.07512 |
| 2026-11-27 | 未能打开（第二次尝试，不登记内容）：Murrugarra-Llerena 等 “Can we trust bounding box annotations for object detection?”（CVPRW 2022），openaccess.thecvf.com 的 HTML 与 PDF 均 HTTP 403。检索摘要称其分析了整数坐标标注下理想检测器的 AP 上限——**未读原文，不得引用**；与 H14 的分析部分可能重叠 | 未确认 | 可能与 H14 重叠（分析部分） | — | — |
| 2026-11-27 | H14-A lit-check（新颖性复核，分析方向）。Borji 2022「Sensitivity of Average Precision to Bounding Box Perturbations」（arXiv 2206.10107v1，仅预印本）：读 arXiv HTML。在 COCO val 上测 1–10 px 平移 GT/预测对 AP 的影响；无 oracle 上界、无 AI-TOD 等整数像素数据集、无每边 floor/ceil 分析；低重叠 | 未确认（预印本） | 低重叠（A1/A2/A3） | — | — |
| 2026-11-27 | Sun 等「Noise-Robust Tiny Object Localization with Flows」（TOLF，arXiv 2601.00617v1，页眉 "Journal: Pattern Recognition" 但未见接收声明，暂记预印本）：读 arXiv HTML。AI-TOD/DOTA-v2/TinyPerson/COCO；贡献是训练期的 RealNVP 流 + 不确定性调制梯度，针对标注噪声；连续残差，非整数像素分布；无 oracle ceiling；低重叠（最接近的相邻工作） | 未确认（预印本，页眉声明未证实） | 低重叠（A1/A2/A3/A4） | — | — |
| 2026-11-27 | Murrugarra-Llerena 等 WACV 2025「Noise-Aware Evaluation of Object Detectors」：第三次尝试（CVF HTML 与 PDF 均 HTTP 403）。未读原文，不得引用；检索摘要称其量化边角标注误差对评测指标的影响 | 未确认 | 可能与 H14 重叠（评测侧） | — | — |
