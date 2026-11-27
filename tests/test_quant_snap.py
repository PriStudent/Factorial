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


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
