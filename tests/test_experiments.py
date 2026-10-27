"""实验脚本的冒烟测试（只测接口与不变量，不产生论断）。"""
import json
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import pre3_refine_predictions as pre3  # noqa: E402


def test_pre3_synthetic_invariants():
    with tempfile.TemporaryDirectory() as d:
        out, pred = os.path.join(d, "m.json"), os.path.join(d, "p.json")
        pre3.main(["--synthetic", "--n-synth", "4", "--out", out, "--out-pred", pred, "--seed", "0"])
        r = json.load(open(out))
        refined = json.load(open(pred))
        # 不变量：只改坐标，不改数量、分数、类别
        gt, raw, ref, _ = pre3.run_synthetic(pre3.main.__globals__["argparse"].Namespace(
            **dict(r["args"], dilation=r["args"]["dilation"])))
        assert len(ref) == len(raw) == len(refined)
        assert [(x["score"], x["category_id"], x["image_id"]) for x in ref] == \
               [(x["score"], x["category_id"], x["image_id"]) for x in raw]
        assert r["stats"]["fitted"] > 0 and 0 <= r["stats"]["accept_rate"] <= 1


def test_pre3_low_score_untouched():
    import numpy as np
    from geophys.synth import make_scene
    img, boxes, _ = make_scene(seed=3)
    b = boxes[0]
    dets = [{"image_id": 1, "category_id": 1, "bbox": [float(b[0]) + .7, float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": 0.01}]
    ns = pre3.main.__globals__["argparse"].Namespace(score_min=0.05, no_prior=False, prior_std=1.0, kappa_power=0.5,
                                                    sigma=0.8, dilation=[0.0, 0.0])
    out, st = pre3.refine_image(img, dets, ns)
    assert out[0]["bbox"] == dets[0]["bbox"] and st["fitted"] == 0
    assert np.isfinite(img).all()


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
