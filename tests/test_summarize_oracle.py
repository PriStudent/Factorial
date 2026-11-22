import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import summarize_oracle as S  # noqa: E402


def _mk(root, name, note, seed, before, after, exit_code=0):
    d = os.path.join(root, name)
    os.makedirs(d)
    json.dump({"note": note, "seed": seed, "exit_code": exit_code}, open(os.path.join(d, "run_card.json"), "w"))
    band = {"n": 10, "hit75_before": before, "hit75_after": after}
    json.dump({"summary": {b: dict(band) for b in S.BANDS}}, open(os.path.join(d, "metrics.json"), "w"))


def test_mean_and_max_delta_and_filters():
    with tempfile.TemporaryDirectory() as t:
        _mk(t, "a", "oracle AI-TOD holdout kappa=0.5 dil=0.0 seed=0", 0, 0.4, 0.3)
        _mk(t, "b", "oracle AI-TOD holdout kappa=0.5 dil=0.0 seed=1", 1, 0.4, 0.5)
        _mk(t, "c", "oracle AI-TOD holdout kappa=0.5 dil=1.0 seed=2", 2, 0.4, 0.0)     # Δ≠0：排除
        _mk(t, "d", "oracle VisDrone val kappa=0.5 dil=0.0 seed=0", 0, 0.6, 0.5, exit_code=1)  # 失败：排除
        _mk(t, "e", "holdout refine something kappa=0.5 dil=0.0", 0, 0.9, 0.1)          # 非 oracle：排除
        res = S.summarize(S.collect(t))
        assert list(res) == ["aitod_holdout"]
        r = res["aitod_holdout"]["k0p5"]["all"]
        assert r["seeds"] == [0, 1]
        assert abs(r["mean_delta"] - 0.0) < 1e-12 and abs(r["max_delta"] - 0.1) < 1e-12


if __name__ == "__main__":
    test_mean_and_max_delta_and_filters()
    print("PASS test_mean_and_max_delta_and_filters")
