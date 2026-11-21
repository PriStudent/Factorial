import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import pre0_calibrate as P  # noqa: E402


def test_edge_errors_exact():
    g = np.array([[10., 10, 20, 20], [50, 50, 60, 60]])
    d = np.array([[10.5, 10, 20, 21], [50, 50, 60, 60], [100, 100, 110, 110]])
    e, sc, gi = P.match_edge_errors(g, d, np.array([0.9, 0.8, 0.7]), 0.5)
    assert len(e) == 2 and gi.tolist() == [0, 1]
    assert np.allclose(e[0], [0.5, 0, 0, 1]) and np.allclose(e[1], 0)


def test_one_to_one():
    g = np.array([[10., 10, 20, 20]])
    d = np.array([[10., 10, 20, 20], [10.2, 10, 20, 20]])
    e, _, _ = P.match_edge_errors(g, d, np.array([0.9, 0.8]), 0.5)
    assert len(e) == 1


def test_band_of():
    assert P.band_of(5, 5) == P.BANDS[0] and P.band_of(10, 10) == P.BANDS[1] and P.band_of(50, 50) == P.BANDS[-1]


def test_calib_on_synth_keeps_exact_gt_close():
    from geophys.synth import make_scene
    img, boxes, _ = make_scene(seed=3, clutter=0.0)
    rows = P.calib_one(img, boxes, 0.8)
    assert len(rows) == len(boxes)
    shifts = [np.abs(r[0] - b).max() for r, b in zip(rows, boxes) if r[1]]
    assert shifts and np.median(shifts) < 1.5


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        try:
            f()
            print("PASS", f.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {f.__name__}: {e!r}")
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    sys.exit(1 if failed else 0)
