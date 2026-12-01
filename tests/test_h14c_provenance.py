"""H14-B addendum section 12: provenance helpers (efa3526 round trip, source names, edge subsets)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.quant.h14b_train import IGNORE_IDX, masked_targets
from experiments.quant.h14c_provenance import edge_keep_mask, efa3526_roundtrip, source_of


def test_roundtrip_keeps_left_and_drops_odd_size():
    b = np.array([[10, 20, 7, 4], [3, 5, 8, 9], [0, 0, 1, 1]], float)
    r = efa3526_roundtrip(b)
    np.testing.assert_array_equal(r[:, :2], b[:, :2])                 # x1, y1 unchanged
    np.testing.assert_array_equal(r[:, 2:], [[6, 4], [8, 8], [0, 0]])  # odd sizes lose 1, even kept
    shifted = efa3526_roundtrip(b + [[100, 200, 0, 0]] * 3)
    np.testing.assert_array_equal(shifted - [[100, 200, 0, 0]] * 3, r)  # commutes with an integer crop offset


def test_source_of_patterns():
    assert source_of("0000001_03499_d_0000006__1120_280.png") == "visdrone"
    assert source_of("P0001__1.0__0___0.png") == "dota"
    assert source_of("000155de5__0_0.png") == "airbus"
    assert source_of("100__0_1800.png") == "xview"
    assert source_of("23449.png") == "dior"


def test_edge_keep_subsets_partition():
    fn = {0: "100__0_1800.png", 1: "P0001__1.0__0___0.png"}
    ids = np.array([0, 1])
    clean, touched = edge_keep_mask(ids, fn, "clean"), edge_keep_mask(ids, fn, "touched")
    np.testing.assert_array_equal(clean, [[1, 1, 0, 0], [1, 1, 1, 1]])
    assert not (clean & touched).any() and (clean | touched).all()
    np.testing.assert_array_equal(edge_keep_mask(ids, fn, "nonlattice"), [[0] * 4, [1] * 4])


def test_masked_targets_honours_edge_keep():
    s = dict(image_id=np.array([0]), category_id=np.zeros(1, np.int64), score=np.ones(1, np.float32),
             pbox=np.array([[10.3, 20.3, 2.0, 2.0]]), gbox=np.array([[10.0, 20.0, 2.0, 2.0]]))
    t, inr = masked_targets(dict(s, edge_keep=np.array([[True, True, False, False]])))
    np.testing.assert_array_equal(inr, [[True, True, False, False]])
    assert (t[0, 2:] == IGNORE_IDX).all() and (t[0, :2] != IGNORE_IDX).all()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
