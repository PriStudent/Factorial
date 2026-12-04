"""交互份额打乱对照。"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments import shuffle_null as S  # noqa: E402
from experiments.diag_size_center import make_variant, match  # noqa: E402


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    anns, dets = [], []
    for i in range(n):
        side = 6.0 if i % 2 else 12.0
        x, y = 20.0 + 40 * (i % 12), 20.0 + 40 * (i // 12)
        anns.append(dict(id=i + 1, image_id=1, category_id=1, bbox=[x, y, side, side], area=side * side, iscrowd=0))
        w, h = side * np.exp(rng.normal(0, 0.3)), side * np.exp(rng.normal(0, 0.3))
        cx, cy = x + side / 2 + rng.normal(0, 1), y + side / 2 + rng.normal(0, 1)
        dets.append(dict(image_id=1, category_id=1, score=float(rng.uniform(0.3, 1)), bbox=[cx - w / 2, cy - h / 2, w, h]))
    gt = dict(images=[dict(id=1, width=800, height=800)], annotations=anns, categories=[dict(id=1, name="v")])
    return gt, dets


def _centre(b):
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def test_shuffle_keeps_centres_and_error_multiset_within_band():
    gt, dets = _data()
    m = match(gt, dets, 1500)
    so, sc = S.shuffled(dets, m, 0)
    for band in (0, 1):
        idx = [i for i, g in m.items() if S.area_band(g) == band]
        err = lambda d: np.sort([np.log(d[i]["bbox"][2] / m[i]["bbox"][2]) for i in idx])
        assert np.allclose(err(dets), err(so)) and np.allclose(err(dets), err(sc))
        assert any(abs(dets[i]["bbox"][2] - so[i]["bbox"][2]) > 1e-6 for i in idx)
    for i, g in m.items():
        assert np.allclose(_centre(so[i]["bbox"]), _centre(dets[i]["bbox"])) and np.allclose(_centre(sc[i]["bbox"]), _centre(g["bbox"]))
        assert so[i]["score"] == dets[i]["score"]
    # size-only 与 joint 不受置换影响
    for v in ("oracle_size", "oracle_both"):
        a = make_variant(v, dets, m, None, 16.0, None, None)[0]
        b = make_variant(v, so, m, None, 16.0, None, None)[0]
        assert np.allclose([d["bbox"] for d in a], [d["bbox"] for d in b])


def test_share_and_end_to_end():
    assert S.share({b: 0.1 for b in S.BANDS}, {b: 0.2 for b in S.BANDS}, {b: 0.3 for b in S.BANDS}, {b: 0.9 for b in S.BANDS})["AP"] == (0.9 - 0.2 - 0.3 + 0.1) / 0.8
    gt, dets = _data()
    with tempfile.TemporaryDirectory() as t:
        g, p, o = (os.path.join(t, n) for n in ("gt.json", "p.json", "o.json"))
        json.dump(gt, open(g, "w"))
        json.dump(dets, open(p, "w"))
        assert S.main(["--dataset", "aitodv2", "--gt", g, "--pred", p, "--perm-seeds", "0", "1", "--out", o]) == 0
        r = json.load(open(o))
    assert r["ap"]["both"]["AP"] > r["ap"]["orig"]["AP"] and set(r["I_shuf_by_seed"]) == {"0", "1"}
    assert "verytiny" in r["dependence"] and "AP_verytiny" in r["I_shuf"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
