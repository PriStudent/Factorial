"""H14-B section 14: shift-sign transfer rule and pooled image-cluster comparison."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.quant.h14b_rule_score import cluster_diff, rule_from_shift, score


def test_rule_mapping():
    np.testing.assert_array_equal(rule_from_shift(np.array([1, 0, 2])), [0, 1, -1])


def test_delta_is_pooled_over_edges_not_mean_over_images():
    # image 0: 1 edge, a right and b wrong; image 1: 9 edges, both right. Pooled difference 1/10, image mean would be 0.5
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = True
    mask[1:3, :] = True
    mask[3, 0] = True
    ha = np.ones((4, 4), bool)
    hb = ha.copy()
    hb[0, 0] = False
    r = cluster_diff(ha, hb, mask, np.array([0, 1, 1, 1]), n_boot=200)
    assert r["n_edges"] == 10 and r["n_images"] == 2
    assert abs(r["delta"] - 0.1) < 1e-12 and abs(r["acc_a"] - 1.0) < 1e-12


def test_perfect_shift_model_gives_perfect_rule():
    rng = np.random.default_rng(0)
    n = 200
    size = np.repeat(np.array([6.0, 10.0]), n // 2)[:, None]            # half very tiny, half tiny
    g = np.c_[rng.integers(10, 500, (n, 2)), size, size].astype(np.float64)
    gx = np.c_[g[:, :2], g[:, :2] + g[:, 2:]]
    off = rng.uniform(0.05, 0.9, (n, 4)) * rng.choice([-1.0, 1.0], (n, 4))
    p = gx + off
    s = dict(image_id=np.tile(np.arange(20), 10), gbox=g, pbox=np.c_[p[:, :2], p[:, 2:] - p[:, :2]])
    k_shift = (off > 0).astype(np.int64)                                  # 1 = box lies in the positive direction of the true edge
    r = score(s, s, k_shift, np.full((n, 4), 2, np.int64), n_boot=100)
    b = r["bands"]
    assert b["all_lt16"]["vs_box"]["acc_a"] == 1.0 and b["all_lt16"]["vs_box"]["acc_b"] == 0.0
    assert b["verytiny"]["vs_box"]["n_edges"] == n * 2 and b["tiny"]["vs_box"]["n_edges"] == n * 2
    assert r["n_pred_class2"] == 0
    worse = score(s, s, 1 - k_shift, np.full((n, 4), 2, np.int64), n_boot=100)
    assert worse["bands"]["all_lt16"]["vs_box"]["acc_a"] == 0.0          # inverted mapping must be all wrong


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
