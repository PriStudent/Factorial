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


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
