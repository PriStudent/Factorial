"""H14-B trainer helpers: masked_targets, acc_in_range, paired bootstrap."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.quant.h14b_train import IGNORE_IDX, acc_in_range, masked_targets, paired_delta_ci, perturb_center


def _samples(pbox_xywh, gbox_xywh, image_id):
    return dict(
        image_id=np.asarray(image_id, np.int64),
        category_id=np.zeros(len(image_id), np.int64),
        score=np.full(len(image_id), 0.9, np.float32),
        pbox=np.asarray(pbox_xywh, np.float64),
        gbox=np.asarray(gbox_xywh, np.float64),
    )


def test_masked_targets_ignores_out_of_range():
    # one in-range row, one out-of-range row
    pbox = [[10.3, 20.3, 2.0, 2.0], [10.0, 20.0, 2.0, 2.0]]
    gbox = [[10.0, 20.0, 2.0, 2.0], [15.0, 25.0, 2.0, 2.0]]
    s = _samples(pbox, gbox, [0, 0])
    t, inr = masked_targets(s)
    assert inr[0].all() and not inr[1].any()
    assert int((t[1] == IGNORE_IDX).sum()) == 4
    assert int((t[0] == IGNORE_IDX).sum()) == 0


def test_acc_in_range_excludes_out_of_range():
    # row 0 in range, row 1 out of range; perfect prediction on row 0
    pbox = [[10.3, 20.3, 2.0, 2.0], [10.0, 20.0, 2.0, 2.0]]
    gbox = [[10.0, 20.0, 2.0, 2.0], [15.0, 25.0, 2.0, 2.0]]
    s = _samples(pbox, gbox, [0, 1])
    t, _ = masked_targets(s)
    k = t.copy()
    k[k == IGNORE_IDX] = 0            # wrong on ignored rows; must not count
    r = acc_in_range(k, s)
    assert r["all"] == 1.0 and r["n_total"] == 4


def test_paired_bootstrap_ci_detects_consistent_improvement():
    # arm_a always correct, arm_b always wrong on in-range edges; delta must be clearly > 0
    rng = np.random.default_rng(0)
    n_imgs = 30
    rows_per_img = 5
    pbox, gbox, iid = [], [], []
    for i in range(n_imgs):
        for _ in range(rows_per_img):
            px = 5 + rng.random() * 0.8 + i * 5
            py = 10 + rng.random() * 0.8 + i * 5
            pbox.append([px, py, 2.0, 2.0])
            gbox.append([round(px), round(py), 2.0, 2.0])
            iid.append(i)
    s = _samples(pbox, gbox, iid)
    t, _ = masked_targets(s)
    k_a = t.copy(); k_a[k_a == IGNORE_IDX] = 0
    k_b = 1 - k_a.clip(min=0)         # flips right/wrong; still 0 or 1 in {0,1}
    k_b[t == IGNORE_IDX] = 0
    r = paired_delta_ci(k_a, k_b, s, n_boot=200, seed=0)
    assert r["delta"] > 0.5
    assert r["ci_excludes_0"] and r["ci95"][0] > 0


def test_perturb_center_keeps_size_and_is_deterministic():
    pbox = np.tile([[10.2, 20.7, 3.4, 5.1]], (50, 1))
    s = _samples(pbox, pbox.copy(), np.arange(50) // 5)
    a = perturb_center(s, 0.5, 100)
    b = perturb_center(s, 0.5, 100)
    np.testing.assert_array_equal(a["pbox"], b["pbox"])                     # same seed -> same shift
    np.testing.assert_array_equal(a["pbox"][:, 2:], s["pbox"][:, 2:])       # width, height unchanged
    assert np.abs(a["pbox"][:, :2] - s["pbox"][:, :2]).std() > 0.2          # centres actually moved
    assert perturb_center(s, 0.0, 100) is s                                 # off by default


def test_shift_sign_target_follows_injected_shift():
    pbox = np.tile([[10.2, 20.7, 3.4, 5.1]], (40, 1))
    s = _samples(pbox, pbox.copy(), np.arange(40) // 4)
    a = perturb_center(s, 2.0, 7, shift_sign=True)
    t, inr = masked_targets(a)
    d = a["shift_sign"]
    assert inr.all()
    np.testing.assert_array_equal(t[:, 0], (d[:, 0] > 0).astype(int))
    np.testing.assert_array_equal(t[:, 3], (d[:, 1] > 0).astype(int))
    assert "shift_sign" not in perturb_center(s, 2.0, 7)                    # lattice mode unchanged


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
