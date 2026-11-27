import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.quant.snap import snap_boxes  # noqa: E402


def test_edges_recover_rounded_label_within_half_pixel():
    rng = np.random.default_rng(0)
    label = np.array([[10, 20, 6, 7], [3, 4, 5, 5]], float)
    x1y1x2y2 = np.c_[label[:, :2], label[:, :2] + label[:, 2:]]
    noisy = x1y1x2y2 + rng.uniform(-0.49, 0.49, x1y1x2y2.shape)
    pred = np.c_[noisy[:, :2], noisy[:, 2:] - noisy[:, :2]]
    out, sel = snap_boxes(pred, "edges", 16)
    assert sel.all()
    np.testing.assert_allclose(out, label)


def test_large_boxes_untouched_and_min_size_one():
    pred = np.array([[0.3, 0.3, 40.2, 40.2], [5.2, 5.2, 0.2, 0.2]], float)
    out, sel = snap_boxes(pred, "edges", 16)
    assert list(sel) == [False, True]
    np.testing.assert_allclose(out[0], pred[0])
    assert out[1, 2] >= 1 and out[1, 3] >= 1


def test_size_keeps_centre_centre_keeps_size():
    pred = np.array([[1.3, 2.6, 5.6, 6.4]], float)
    s, _ = snap_boxes(pred, "size", 16)
    np.testing.assert_allclose(s[0, :2] + s[0, 2:] / 2, pred[0, :2] + pred[0, 2:] / 2)
    np.testing.assert_allclose(s[0, 2:], [6, 6])
    c, _ = snap_boxes(pred, "centre", 16)
    np.testing.assert_allclose(c[0], [1, 3, 5.6, 6.4])


def test_per_threshold_mean_equals_summarized_ap():
    from eval.np_cocoeval import COCOEvalNP, params_aitod
    from experiments.quant.per_thr import ap_per_threshold
    rng = np.random.default_rng(1)
    gt = dict(images=[dict(id=i) for i in range(5)], categories=[dict(id=1), dict(id=2)], annotations=[])
    dets = []
    for i in range(5):
        for k in range(6):
            w = float(rng.uniform(3, 30))
            x, y = float(rng.uniform(0, 200)), float(rng.uniform(0, 200))
            c = int(rng.integers(1, 3))
            gt["annotations"].append(dict(id=len(gt["annotations"]) + 1, image_id=i, category_id=c, bbox=[x, y, w, w], area=w * w, iscrowd=0))
            dets.append(dict(image_id=i, category_id=c, bbox=[x + rng.normal(0, 1), y + rng.normal(0, 1), w, w], score=float(rng.uniform())))
    P = params_aitod()
    E = COCOEvalNP(gt, dets, P).evaluate()
    acc = E.accumulate()
    per = ap_per_threshold(acc, P)
    summ = E.summarize(acc)
    for lbl, key in [("all", "AP"), ("verytiny", "AP_verytiny"), ("tiny", "AP_tiny"), ("small", "AP_small")]:
        row = [v for v in per[lbl] if v == v]
        if row:
            assert abs(np.mean(row) - summ[key]) < 1e-9, (lbl, np.mean(row), summ[key])


def test_decode_selective_and_bayes_behaviour():
    from experiments.quant import decode as Q
    p = np.array([[10.1, 20.45, 16.05, 27.3]])
    np.testing.assert_allclose(Q.selective(p, 0.2), [[10, 20.45, 16, 27.3]])
    np.testing.assert_allclose(Q.selective(p, 0.5), [[10, 20, 16, 27]])
    # prediction almost on the grid with small sigma: the integer label is near-certain -> bayes picks it
    rng = np.random.default_rng(0)
    q = Q.bayes(np.array([[5.02, 7.97, 11.03, 13.99]]), 0.1, 64, rng)
    np.testing.assert_allclose(q, [[5, 8, 11, 14]])
    # every chosen candidate is one of floor / ceil / continuous per edge
    P = np.random.default_rng(3).uniform(0, 50, (50, 2))
    P = np.c_[P, P + np.random.default_rng(4).uniform(2, 12, (50, 2))]
    q = Q.bayes(P, 0.6, 16, np.random.default_rng(1))
    ok = (np.isclose(q, np.floor(P)) | np.isclose(q, np.ceil(P)) | np.isclose(q, P))
    assert ok.all()
    # the chosen candidate's expected hits is >= that of the continuous box and the rounded box (same label samples)
    L = Q.sample_labels(P[:5], 0.6, 16, np.random.default_rng(2))
    C, bad = Q.candidates(P[:5])
    sc = Q.expected_hits(C, L); sc[bad] = -1
    best = sc.max(1)
    cont = Q.expected_hits(P[:5, None, :], L)[:, 0]
    assert (best >= cont - 1e-12).all()


def test_oracle_choose_never_worse_and_exact_when_possible():
    from experiments.quant.decode import THRS, iou_xyxy
    from experiments.quant.oracle_decode import oracle_choose
    g = np.array([[10, 10, 16, 17], [3, 3, 7, 7]], float)
    p = g + np.array([[0.4, -0.3, 0.2, 0.45], [0.9, 0.1, -0.6, 0.3]])
    q = oracle_choose(p, g)
    np.testing.assert_allclose(q[0], g[0])  # every edge within 0.5 px -> rounding is exact
    before = (iou_xyxy(p, g)[:, None] >= THRS).mean(-1)
    after = (iou_xyxy(q, g)[:, None] >= THRS).mean(-1)
    assert (after >= before - 1e-12).all()


def test_lattice_targets_and_apply():
    from experiments.quant.lattice import apply_classes, lattice_targets
    p = np.array([[10.3, 20.6, 5.4, 6.1]])          # xyxy 10.3, 20.6, 15.7, 26.7
    g = np.array([[10, 21, 6, 5]], float)           # xyxy 10, 21, 16, 26
    k = lattice_targets(p, g)
    assert k.tolist() == [[0, 1, 1, 0]]
    np.testing.assert_allclose(apply_classes(p, k), g)
    # gt more than one pixel away -> nearest of floor / ceil / keep, here the continuous value (keep = 2) is not nearest
    g2 = np.array([[7, 20, 9, 7]], float)
    k2 = lattice_targets(p, g2)
    assert k2[0, 0] == 0  # floor(10.3)=10 is nearer to 7 than 10.3 is
    np.testing.assert_allclose(apply_classes(p, np.full((1, 4), 2)), p)


def test_lattice_model_starts_uniform():
    import torch
    from experiments.quant.lattice import make_model
    m = make_model("box", 2, 8).eval()
    out = m(torch.zeros(3, 3, 64, 64), torch.zeros(3, 3), torch.zeros(3, dtype=torch.long))
    assert out.shape == (3, 12) and torch.all(out == 0)


def test_rounding_acc_summary():
    from experiments.quant.rounding_acc import summarize
    g = np.array([[10, 10, 16, 16], [3, 3, 7, 8]], float)
    p = g + np.array([[0.3, -0.2, 0.4, 0.1], [0.7, -0.6, 0.2, 1.5]])
    s = summarize(p, g)
    # edges within 1 px: 7 of 8; rounding recovers the label for 0.3, -0.2, 0.4, 0.1, 0.2 -> 5 of 7
    assert s["n_edges_within_one"] == 7
    assert abs(s["rounding_acc"] - 5 / 7) < 1e-12
    # labels with float noise (as stored in the AI-TOD-v2 json) must give the same answer
    s2 = summarize(p, g - 1e-13)
    assert abs(s2["rounding_acc"] - 5 / 7) < 1e-12


def test_lattice_decode_cells_and_accuracy():
    from experiments.quant.lattice_decode import accuracy, cell_decode
    m = np.array([[10.4, 20.6, 15.45, 26.2]])
    base = np.floor(m).astype(int) - 1
    mass = np.zeros((1, 4, 4))
    mass[0, :, 2] = 0.7   # cell base+2 = floor(m)+1 = ceil(m)
    mass[0, :, 1] = 0.3
    q, snap = cell_decode(m, base, mass, 0.0)
    np.testing.assert_allclose(q, np.ceil(m))
    q2, snap2 = cell_decode(m, base, mass, 0.8)
    np.testing.assert_allclose(q2, m) and not snap2.any()
    g = np.array([[11, 21, 16, 26]], float) - 1e-13            # float noise as in the json
    r = accuracy(m, base, mass, g)
    assert r["n_edges_near"] == 4 and abs(r["acc_cell"] - 0.75) < 1e-12 and abs(r["acc_round"] - 0.5) < 1e-12


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
