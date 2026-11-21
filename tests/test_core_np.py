"""NumPy 参考实现的单元测试。可用 pytest 运行，也可直接 `python tests/test_core_np.py`。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geophys.core_np import gcm, metrics, psf  # noqa: E402
from geophys.synth import make_scene  # noqa: E402


# ---------- 命题 4：误差预算表必须与提案文档一致 ----------
def test_iou_budget_matches_proposal_table():
    table = {4: (1.33, 0.57), 8: (2.67, 1.14), 12: (4.00, 1.71), 16: (5.33, 2.29)}
    for w, (d50, d75) in table.items():
        assert abs(metrics.max_shift_for_iou(w, 0.5) - d50) < 0.01
        assert abs(metrics.max_shift_for_iou(w, 0.75) - d75) < 0.01
    lo, hi = metrics.scale_bounds_for_iou(0.75)
    assert abs(lo - (-0.134)) < 1e-3 and abs(hi - 0.155) < 1e-3


def test_iou_budget_agrees_with_direct_iou():
    # 把边长 8 的框平移 δ_max，直接算出的 IoU 应正好等于阈值
    w, t = 8.0, 0.75
    d = metrics.max_shift_for_iou(w, t)
    a = np.array([[0, 0, w, w]])
    b = np.array([[d, 0, w + d, w]])
    assert abs(metrics.pairwise_iou(a, b)[0, 0] - t) < 1e-9


def test_nwd_formula():
    # 完全相同的框 NWD≈1；同尺寸、中心相距 12.7 像素时 NWD≈e^-1
    a = np.array([[0, 0, 10, 10]])
    assert abs(metrics.pairwise_nwd(a, a)[0, 0] - 1) < 1e-3
    b = np.array([[12.7, 0, 22.7, 10]])
    assert abs(metrics.pairwise_nwd(a, b)[0, 0] - np.exp(-1)) < 1e-3


# ---------- PSF 渲染：解析公式必须与独立的超采样渲染一致 ----------
def test_analytic_render_matches_supersampled():
    img, boxes, pols = make_scene(h=48, w=48, n_obj=1, noise_sigma=0.0, bg_gradient=0.0,
                                  bg_level=0.0, contrast=(50, 50), psf_sigma=0.8, seed=3)
    b, amp = boxes[0], 50.0 * pols[0]
    ana = psf.render(b, img.shape, (0.0, 0.0), 0.8, A=amp)
    err = np.abs(ana - img).max()
    assert err < 0.02 * abs(amp), err


# ---------- PGBR：从扰动框恢复真实边界 ----------
def test_fit_recovers_subpixel_edges():
    rng = np.random.default_rng(0)
    errs_before, errs_after = [], []
    n_acc = n_all = 0
    for seed in range(10):
        img, boxes, _ = make_scene(h=64, w=64, n_obj=3, noise_sigma=2.0, psf_sigma=0.8, seed=seed)
        b0 = boxes + rng.normal(0, 0.8, boxes.shape)
        refined, results = psf.refine_boxes(img, b0, 0.8, prior_std=0.8)  # 含邻近目标掩膜
        n_acc += sum(r is not None and r.accepted for r in results)
        n_all += len(results)
        errs_before += list(np.abs(b0 - boxes).mean(1))
        errs_after += list(np.abs(refined - boxes).mean(1))
    eb, ea = float(np.mean(errs_before)), float(np.mean(errs_after))
    print(f"  平均边误差: 扰动后 {eb:.3f}px -> 拟合后 {ea:.3f}px，采纳率 {n_acc / n_all:.2f}")
    assert n_acc / n_all > 0.9 and ea < 0.5 * eb


def test_refinement_never_hurts_under_heavy_clutter():
    """回归测试：强杂波下，物理修正后的 IoU≥0.75 命中率不得低于修正前（D 节“先证明不添乱”）。

    背景：早期版本（无先验、只用 BIC 检验）在杂波幅度 50 时把命中率从 0.38 降到 0.09。
    """
    rng = np.random.default_rng(0)
    before, after = [], []
    for s in range(15):
        img, gt, _ = make_scene(h=128, w=128, n_obj=10, size_range=(3.0, 20.0),
                                noise_sigma=2.0, clutter=50.0, seed=1000 + s)
        noisy = gt + rng.normal(0, 1.0, gt.shape)
        refined, _ = psf.refine_boxes(img, noisy, 0.8, prior_std=1.0)
        before += list(np.diag(metrics.pairwise_iou(noisy, gt)))
        after += list(np.diag(metrics.pairwise_iou(refined, gt)))
    hb, ha = np.mean(np.array(before) >= 0.75), np.mean(np.array(after) >= 0.75)
    print(f"  强杂波下 IoU≥0.75 命中率: {hb:.3f} -> {ha:.3f}")
    assert ha >= hb - 0.01


def test_model_selection_rejects_background_only():
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:24, 0:24]
    win = 100 + 0.3 * xx + rng.normal(0, 2.0, (24, 24))      # 只有平面背景 + 噪声
    res = psf.fit_box(win, (0.0, 0.0), np.array([9.0, 9.0, 15.0, 15.0]), sigma=0.8)
    assert not res.accepted, res.delta_bic


def test_dilation_calibration_recovers_offset():
    rng = np.random.default_rng(2)
    phys = rng.uniform(0, 50, (200, 2))
    phys = np.concatenate([phys, phys + rng.uniform(4, 12, (200, 2))], 1)
    gt = psf.apply_dilation(phys, (0.6, 0.4)) + rng.normal(0, 0.1, phys.shape)
    dx, dy = psf.fit_dilation(phys, gt)
    assert abs(dx - 0.6) < 0.05 and abs(dy - 0.4) < 0.05


# ---------- GCM：亚像素锚点与噪声控制 ----------
def _match(anchors, boxes, radius=2.0):
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    if len(anchors) == 0:
        return np.zeros(len(boxes), bool), np.zeros(0, bool), np.zeros(len(boxes))
    d = np.linalg.norm(anchors[:, None, :2] - centers[None], axis=2)
    hit_gt = d.min(0) < radius
    hit_anchor = d.min(1) < radius
    return hit_gt, hit_anchor, d.min(0)


def test_gcm_recall_and_subpixel_centers():
    rec, cerr = [], []
    for seed in range(5):
        img, boxes, _ = make_scene(n_obj=12, size_range=(4, 10), noise_sigma=2.0, seed=seed)
        a = gcm.detect_anchors(img)
        hit, _, dmin = _match(a, boxes)
        rec.append(hit.mean())
        cerr.extend(dmin[hit])
    r, e = float(np.mean(rec)), float(np.median(cerr))
    print(f"  无杂波时召回率 {r:.2f}，中心误差中位数 {e:.3f}px")
    assert r > 0.9 and e < 0.6


def test_gcm_no_peaks_on_pure_noise():
    rng = np.random.default_rng(5)
    img = 100 + rng.normal(0, 3.0, (128, 128))
    a = gcm.detect_anchors(img)
    print(f"  纯噪声图上的伪峰数: {len(a)}")
    assert len(a) <= 2


def test_gcm_false_peaks_grow_with_clutter():
    """不是证明 GCM 抗杂波，而是把“杂波下伪峰增多”这个风险量化出来（E7 的雏形）。"""
    stats = []
    for clutter in (0.0, 20.0, 40.0):
        fp, n = 0, 0
        for seed in range(8):
            img, boxes, _ = make_scene(n_obj=10, noise_sigma=2.0, clutter=clutter, seed=seed)
            a = gcm.detect_anchors(img)
            _, hit_a, _ = _match(a, boxes)
            fp += int((~hit_a).sum())
            n += len(boxes)
        stats.append(fp / n)
    print(f"  每个真实目标对应的伪峰数（杂波幅度 0/20/40）: {[round(s, 2) for s in stats]}")
    assert stats[0] <= stats[-1]


def test_fit_box_fully_masked_window_is_rejected_not_crash():
    """真实 AI-TOD 中相邻 GT 框把整个窗口掩光（密集场景）曾使 lstsq 不收敛；应原样返回并判为未接受。"""
    win = np.random.default_rng(0).normal(size=(17, 17))
    box0 = np.array([5.0, 5.0, 11.0, 11.0])
    r = psf.fit_box(win, (0.0, 0.0), box0, 0.8, prior_std=None, mask=np.zeros_like(win))
    assert not r.accepted and np.allclose(r.box, box0)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        try:
            f()
            print(f"PASS {f.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {f.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    sys.exit(1 if failed else 0)
