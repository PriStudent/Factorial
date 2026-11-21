"""物理引导边界复原 PGBR（NumPy 参考实现，本环境已测试）。

成像模型（提案方法 B 节，背景按 D 节改为平面）：
    R(i, j) = b0 + b1·(x - xc) + b2·(y - yc) + A · Ex(j) · Ey(i)
其中 Ex 是矩形 [x1, x2] 经高斯 PSF（σ_p）模糊后在像素 [j, j+1) 上的积分：
    Ex(j) = σ_p·[ψ((j+1-x1)/σ_p) - ψ((j-x1)/σ_p) - ψ((j+1-x2)/σ_p) + ψ((j-x2)/σ_p)]
    ψ(t) = t·Φ(t) + φ(t)
σ_p → 0 时 Ex(j) 退化为像素与区间 [x1, x2] 的重叠长度。

拟合流程（变量投影）：
    给定框 → (b0, b1, b2, A) 是线性的，闭式加权最小二乘求解；
    框的 4 个参数用带阻尼的 Gauss-Newton 更新，只接受使代价下降的步（防止越修越偏）。
模型选择：比较“平面背景 + 目标”与“仅平面背景”的 BIC，前者不显著更优就不启用物理修正。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

_SQRT2PI = np.sqrt(2 * np.pi)


def _phi(t):
    return np.exp(-0.5 * t * t) / _SQRT2PI


def _psi(t):
    return t * ndtr(t) + _phi(t)


def edge_profile(coords: np.ndarray, lo: float, hi: float, sigma: float):
    """返回 (E, dE/dlo, dE/dhi)，coords 为像素左边界（整数网格）。"""
    a, b = coords, coords + 1.0
    s = max(sigma, 1e-6)
    E = s * (_psi((b - lo) / s) - _psi((a - lo) / s) - _psi((b - hi) / s) + _psi((a - hi) / s))
    dlo = -(ndtr((b - lo) / s) - ndtr((a - lo) / s))
    dhi = ndtr((b - hi) / s) - ndtr((a - hi) / s)
    return E, dlo, dhi


def render(box: np.ndarray, shape: tuple[int, int], origin: tuple[float, float], sigma: float,
           A: float = 1.0, bg: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """在窗口内渲染。origin=(x0, y0) 为窗口左上角在原图中的坐标，box 为原图 xyxy。"""
    h, w = shape
    xs = origin[0] + np.arange(w)
    ys = origin[1] + np.arange(h)
    Ex, _, _ = edge_profile(xs, box[0], box[2], sigma)
    Ey, _, _ = edge_profile(ys, box[1], box[3], sigma)
    yy, xx = np.mgrid[0:h, 0:w]
    return bg[0] + bg[1] * (xx - w / 2) + bg[2] * (yy - h / 2) + A * np.outer(Ey, Ex)


@dataclass
class FitResult:
    box: np.ndarray            # 拟合后的 xyxy（原图坐标）
    A: float
    bg: np.ndarray             # (b0, b1, b2)
    rss: float
    rss_bg_only: float
    delta_bic: float           # BIC(仅背景) - BIC(背景+目标)，越大越支持“这里有目标”
    accepted: bool             # 是否通过模型选择检验 + 信息量门控
    n_iter: int
    post_std: np.ndarray = None  # 四条边的后验标准差（像素）
    kappa: float = 1.0           # 空间相关修正系数（>1 表示残差呈杂波状）


def _design(win, box, origin, sigma):
    h, w = win.shape
    xs = origin[0] + np.arange(w)
    ys = origin[1] + np.arange(h)
    Ex, dEx1, dEx2 = edge_profile(xs, box[0], box[2], sigma)
    Ey, dEy1, dEy2 = edge_profile(ys, box[1], box[3], sigma)
    yy, xx = np.mgrid[0:h, 0:w]
    tmpl = np.outer(Ey, Ex)
    X = np.stack([np.ones(win.size), (xx - w / 2).ravel(), (yy - h / 2).ravel(), tmpl.ravel()], 1)
    dT = np.stack([np.outer(Ey, dEx1).ravel(), np.outer(dEy1, Ex).ravel(),
                   np.outer(Ey, dEx2).ravel(), np.outer(dEy2, Ex).ravel()], 1)
    return X, dT


def _wls(X, y, wts):
    sw = np.sqrt(wts)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    r = y - X @ coef
    return coef, r


def _huber_weights(r, m, k=1.345):
    """Huber 权重；尺度用掩膜内残差的 MAD 估计。"""
    rr = r[m > 0]
    s = 1.4826 * np.median(np.abs(rr - np.median(rr))) + 1e-12
    a = np.abs(r) / s
    return np.where(a <= k, 1.0, k / a)


def _lag1_corr(r2d: np.ndarray) -> tuple[float, float]:
    """残差在 x、y 方向的一阶自相关，用来判断残差是否是空间相关的杂波而非白噪声。"""
    r = r2d - r2d.mean()
    v = (r * r).mean() + 1e-12
    rx = float((r[:, 1:] * r[:, :-1]).mean() / v) if r.shape[1] > 1 else 0.0
    ry = float((r[1:, :] * r[:-1, :]).mean() / v) if r.shape[0] > 1 else 0.0
    return float(np.clip(rx, 0, 0.95)), float(np.clip(ry, 0, 0.95))


def _background_noise(win, origin, box0, resid_bg, m2d, pad):
    """用框外 pad 像素以外的背景残差（相对平面背景）估计噪声方差与一阶自相关。

    相关性按行/列计算，只用两侧像素都落在背景区域内的相邻像素对。背景像素太少时退回整窗残差。
    """
    h, w = win.shape
    xc = origin[0] + np.arange(w) + 0.5
    yc = origin[1] + np.arange(h) + 0.5
    outside = ((xc[None, :] < box0[0] - pad) | (xc[None, :] > box0[2] + pad) |
               (yc[:, None] < box0[1] - pad) | (yc[:, None] > box0[3] + pad)) & (m2d > 0)
    if outside.sum() < 20:
        outside = m2d > 0
    # 只在背景像素上拟合平面，再取残差；若用含目标的整窗平面残差，目标信号会泄漏进噪声估计
    yy, xx = np.mgrid[0:h, 0:w]
    Xo = np.stack([np.ones(outside.sum()), xx[outside] - w / 2, yy[outside] - h / 2], 1)
    coef, *_ = np.linalg.lstsq(Xo, win[outside], rcond=None)
    plane = coef[0] + coef[1] * (xx - w / 2) + coef[2] * (yy - h / 2)
    resid_bg = win - plane
    r = resid_bg - np.median(resid_bg[outside])
    rmad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else 0.0
    s2 = rmad(r[outside]) ** 2 + 1e-12
    # 稳健相关估计：白噪声时 var(相邻差) = 2σ²，空间相关 ρ 使其缩小为 2σ²(1-ρ)。
    # 用 MAD 代替方差，窗口内稀疏的邻近目标对估计影响很小。
    px = outside[:, 1:] & outside[:, :-1]
    py = outside[1:, :] & outside[:-1, :]
    dx = (r[:, 1:] - r[:, :-1])[px]
    dy = (r[1:, :] - r[:-1, :])[py]
    rx = 1 - rmad(dx) ** 2 / (2 * s2) if dx.size > 10 else 0.0
    ry = 1 - rmad(dy) ** 2 / (2 * s2) if dy.size > 10 else 0.0
    return s2, (float(np.clip(rx, 0, 0.95)), float(np.clip(ry, 0, 0.95)))


def fit_box(win: np.ndarray, origin: tuple[float, float], box0: np.ndarray, sigma: float,
            prior_std: float | None = 1.0, gate_ratio: float = 0.7, kappa_power: float = 0.5,
            max_iter: int = 15, max_step: float = 0.5, mask: np.ndarray | None = None,
            min_size: float = 1.0, bic_margin: float = 10.0, min_pixels: int = 20) -> FitResult:
    """在窗口 win 内，从初始框 box0 出发拟合物理模型（MAP 估计）。

    prior_std: 检测器给出的框的先验标准差（像素）。None 表示不用先验（纯最大似然，仅供对照）。
        目标函数 = Σ w·r² / (s²·κ) + Σ (box - box0)² / prior_std²
        s² 为残差噪声方差（MAD 估计），κ 为空间相关修正：残差的一阶自相关越强（杂波越明显），
        κ 越大、数据项越弱，估计自动退回检测器的框。
    gate_ratio: 后验标准差 / 先验标准差 必须低于该值才采纳修正，即“数据确实提供了信息”。
    kappa_power: 空间相关修正的强度。1 为完整的 AR(1) 有效样本修正（最保守），0 为不修正。
        它决定“安全”与“收益”的取舍，取值必须在验证集上选，见 experiments/pre2 的扫描结果。
    mask: 与 win 同形的 0/1 权重，用于掩掉相邻目标（D 节“邻近目标掩膜”）。
    min_pixels: 掩膜后有效像素少于该数（模型有 8 个参数）时不拟合，原样返回 box0 且 accepted=False
        （相邻框把整个窗口掩光的密集场景在真实 AI-TOD 数据上出现过：lstsq 不收敛）。
    max_step: 每次迭代每条边最多移动的像素数。
    """
    y = np.asarray(win, float).ravel()
    m = np.ones_like(y) if mask is None else np.asarray(mask, float).ravel()
    n = int(m.sum())
    box0 = np.asarray(box0, float)
    box = box0.copy()
    if n < min_pixels:
        return FitResult(box=box, A=0.0, bg=np.zeros(3), rss=0.0, rss_bg_only=0.0, delta_bic=float("-inf"),
                         accepted=False, n_iter=0, post_std=np.full(4, np.inf), kappa=1.0)

    # 仅背景模型（平面）
    Xb = _design(win, box, origin, sigma)[0][:, :3]
    _, rb = _wls(Xb, y, m)
    rss_bg = float(np.sum(m * rb ** 2))

    X, dT = _design(win, box, origin, sigma)
    coef, r = _wls(X, y, m)
    wts = m * _huber_weights(r, m)                   # 鲁棒权重（初次拟合后计算一次）
    coef, r = _wls(X, y, wts)

    # 噪声尺度与空间相关修正（AR(1) 近似下有效样本数缩小的倍数）。
    # 只用远离目标的背景像素估计：若用初始框处的残差，框本身的误差会产生结构化残差，被误判为杂波。
    s2, (rx, ry) = _background_noise(win, origin, box0, rb.reshape(win.shape), m.reshape(win.shape),
                                     pad=1.5 + 2 * (prior_std or 1.0))
    kappa = ((1 + rx) / (1 - rx) * (1 + ry) / (1 - ry)) ** kappa_power
    scale = 1.0 / (s2 * kappa)
    pw = 0.0 if prior_std is None else 1.0 / prior_std ** 2

    def objective(bx, rr_):
        return float(scale * np.sum(wts * rr_ ** 2) + pw * np.sum((bx - box0) ** 2))

    cost = objective(box, r)
    lam = 1e-2
    it = 0
    H = np.eye(4)
    for it in range(1, max_iter + 1):
        A = coef[3]
        J = -A * dT                                  # 残差对框参数的雅可比（r = y - model）
        H = scale * (J.T @ (J * wts[:, None])) + pw * np.eye(4)
        g = scale * (J.T @ (wts * r)) + pw * (box - box0)
        step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
        step = np.clip(step, -max_step, max_step)
        cand = box + step
        if cand[2] - cand[0] < min_size or cand[3] - cand[1] < min_size:
            lam *= 10
            continue
        Xc, dTc = _design(win, cand, origin, sigma)
        coef_c, r_c = _wls(Xc, y, wts)
        cost_c = objective(cand, r_c)
        if cost_c < cost:                            # 只接受使目标函数下降的更新
            box, X, dT, coef, r, cost = cand, Xc, dTc, coef_c, r_c, cost_c
            lam = max(lam / 3, 1e-6)
            if np.max(np.abs(step)) < 1e-3:
                break
        else:
            lam *= 10
            if lam > 1e6:
                break

    # 收敛点处的后验协方差（Laplace 近似）
    J = -coef[3] * dT
    H = scale * (J.T @ (J * wts[:, None])) + pw * np.eye(4)
    try:
        post_std = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    except np.linalg.LinAlgError:
        post_std = np.full(4, np.inf)

    rss = float(np.sum(m * r ** 2))
    k_bg, k_full = 3, 8
    bic = lambda rss_, k: n * np.log(max(rss_, 1e-12) / n) + k * np.log(n)
    dbic = float(bic(rss_bg, k_bg) - bic(rss, k_full))
    informative = True if prior_std is None else bool(post_std.mean() < gate_ratio * prior_std)
    return FitResult(box=box, A=float(coef[3]), bg=coef[:3].copy(), rss=rss, rss_bg_only=rss_bg,
                     delta_bic=dbic, accepted=bool(dbic > bic_margin and informative), n_iter=it,
                     post_std=post_std, kappa=float(kappa))


def crop_window(img: np.ndarray, box: np.ndarray, scale: float = 3.0, min_size: int = 17):
    """以框为中心裁 scale 倍大小（至少 min_size）的窗口，返回 (win, origin)。"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(scale * max(box[2] - box[0], box[3] - box[1]), min_size) / 2
    x0 = int(np.floor(max(cx - half, 0)))
    y0 = int(np.floor(max(cy - half, 0)))
    x1 = int(np.ceil(min(cx + half, img.shape[1])))
    y1 = int(np.ceil(min(cy + half, img.shape[0])))
    return img[y0:y1, x0:x1], (float(x0), float(y0))


def neighbor_mask(shape, origin, boxes_other: np.ndarray, pad: float = 2.0) -> np.ndarray:
    """窗口内其他候选框（外扩 pad 像素）区域置 0，其余为 1（D 节“邻近目标掩膜”）。"""
    h, w = shape
    xc = origin[0] + np.arange(w) + 0.5
    yc = origin[1] + np.arange(h) + 0.5
    m = np.ones(shape)
    for o in boxes_other:
        inx = (xc >= o[0] - pad) & (xc <= o[2] + pad)
        iny = (yc >= o[1] - pad) & (yc <= o[3] + pad)
        m[np.ix_(iny, inx)] = 0.0
    return m


def refine_boxes(img: np.ndarray, boxes: np.ndarray, sigma: float, mask_neighbors: bool = True, **kw):
    """对一组框逐个拟合；未通过检验的框保持原样。

    mask_neighbors: 用同一图中的其他候选框构造邻近目标掩膜。实际使用时这些框来自检测器输出。
    """
    boxes = np.asarray(boxes, float)
    out, results = [], []
    for k, b in enumerate(boxes):
        win, origin = crop_window(img, b)
        if win.shape[0] < 5 or win.shape[1] < 5:
            out.append(b)
            results.append(None)
            continue
        mask = neighbor_mask(win.shape, origin, np.delete(boxes, k, 0)) if mask_neighbors else None
        res = fit_box(win, origin, b, sigma, mask=mask, **kw)
        out.append(res.box if res.accepted else b)
        results.append(res)
    return np.array(out).reshape(-1, 4), results


def fit_dilation(phys_boxes: np.ndarray, gt_boxes: np.ndarray) -> tuple[float, float]:
    """标注口径校准（E 节第 5 条）：估计人工标注框相对物理边界的系统外扩量（像素，x 与 y 各一个）。

    取中位数以抵抗个别拟合失败。返回值应在 E8 中报告。
    """
    p, g = np.asarray(phys_boxes, float), np.asarray(gt_boxes, float)
    dx = ((g[:, 2] - g[:, 0]) - (p[:, 2] - p[:, 0])) / 2
    dy = ((g[:, 3] - g[:, 1]) - (p[:, 3] - p[:, 1])) / 2
    return float(np.median(dx)), float(np.median(dy))


def apply_dilation(boxes: np.ndarray, d: tuple[float, float]) -> np.ndarray:
    b = np.asarray(boxes, float).copy()
    b[:, 0] -= d[0]
    b[:, 2] += d[0]
    b[:, 1] -= d[1]
    b[:, 3] += d[1]
    return b
