"""H14-B step 0 helpers (filtering, majority, acc)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.quant.h14b_step0 import lattice_targets_mask, majority_acc, majority_per_edge


def test_lattice_targets_and_inrange_basic():
    # xywh
    pbox = np.array([[10.3, 20.7, 4.0, 4.0]])    # xyxy = (10.3, 20.7, 14.3, 24.7)
    gbox = np.array([[10.0, 21.0, 4.0, 4.0]])    # xyxy = (10.0, 21.0, 14.0, 25.0)
    cls, inr = lattice_targets_mask(pbox, gbox)
    # p-g per edge: 0.3, -0.3, 0.3, -0.3 -> all in range
    assert inr.all()
    # per-edge argmin{floor,ceil,keep} with keep=p:
    #  x1: floor 10 (d=0), ceil 11 (d=1), keep 10.3 (d=0.3) -> 0 (floor)
    #  y1: floor 20 (d=1), ceil 21 (d=0), keep 20.7 (d=0.3) -> 1 (ceil)
    #  x2: floor 14 (d=0), ceil 15 (d=1), keep 14.3 (d=0.3) -> 0 (floor)
    #  y2: floor 24 (d=1), ceil 25 (d=0), keep 24.7 (d=0.3) -> 1 (ceil)
    np.testing.assert_array_equal(cls, [[0, 1, 0, 1]])


def test_out_of_range_masked_out():
    pbox = np.array([[10.3, 20.0, 4.0, 4.0]])    # xyxy = (10.3, 20, 14.3, 24)
    gbox = np.array([[12.0, 23.0, 4.0, 4.0]])    # xyxy = (12, 23, 16, 27) -> |p-g| per edge = 1.7, 3, 1.7, 3
    _, inr = lattice_targets_mask(pbox, gbox)
    assert not inr.any()


def test_keep_class_never_chosen_for_integer_gt_and_float_p():
    rng = np.random.default_rng(0)
    N = 1000
    g_int = rng.integers(10, 50, size=(N, 4)).astype(float)
    # p differs by ±0.4 at most; integer g ensures floor or ceil always beats keep
    offs = (rng.random((N, 4)) - 0.5) * 0.8
    p_xyxy = g_int + offs
    # pack as xywh: col 0,1 = x1,y1; col 2,3 = w,h = x2-x1, y2-y1
    pbox = np.c_[p_xyxy[:, :2], p_xyxy[:, 2:] - p_xyxy[:, :2]]
    gbox = np.c_[g_int[:, :2], g_int[:, 2:] - g_int[:, :2]]
    cls, inr = lattice_targets_mask(pbox, gbox)
    assert inr.all()
    assert int((cls == 2).sum()) == 0            # keep never optimal when p is non-integer and g is integer


def test_majority_and_acc():
    # 3 edges with p mostly below integer (floor wins)
    N = 10
    pbox = np.tile(np.array([[1.3, 2.3, 3.3, 4.3]]), (N, 1)).astype(float)   # w,h via xywh means col2/3 are sizes
    pbox[:, 2:] = pbox[:, :2] + 2                                             # xyxy ends +2 later; make xywh real
    # redo: build real xywh.
    pbox = np.tile(np.array([[1.3, 2.3, 2.0, 2.0]]), (N, 1)).astype(float)
    gbox = np.tile(np.array([[1.0, 2.0, 2.0, 2.0]]), (N, 1)).astype(float)
    cls, inr = lattice_targets_mask(pbox, gbox)
    assert inr.all()
    maj = majority_per_edge(cls, inr)
    # all rows identical → majority = that row
    np.testing.assert_array_equal(maj, cls[0])
    acc_all, acc_per, counts = majority_acc(cls, inr, maj)
    assert acc_all == 1.0 and counts["n_total"] == N * 4


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
