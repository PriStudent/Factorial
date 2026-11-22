"""experiments/diag_size_center.py 的单元测试（CPU，合成小例子）。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.np_cocoeval import COCOEvalNP, params_aitod  # noqa: E402
from experiments import diag_size_center as D  # noqa: E402


def _gt():
    anns, k = [], 1
    for img in (1, 2):
        for j in range(4):
            x, y = 20 + 30 * j, 20
            anns.append(dict(id=k, image_id=img, category_id=1, bbox=[x, y, 6.0, 6.0], area=36.0, iscrowd=0))
            k += 1
    return dict(images=[dict(id=1, width=200, height=200), dict(id=2, width=200, height=200)],
                annotations=anns, categories=[dict(id=1, name="c")])


def _dets(gt, dc=(1.5, 0.0), scale=1.2):
    # 6×6 gt：原样 IoU≈0.535；只修尺寸 0.6；只修中心 ≈0.694（预测不完全包住 gt，两种误差都起作用）
    out = []
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        cx, cy = x + w / 2 + dc[0], y + h / 2 + dc[1]
        out.append(dict(image_id=a["image_id"], category_id=1, score=0.9,
                        bbox=[cx - w * scale / 2, cy - h * scale / 2, w * scale, h * scale]))
    return out


def _ap(gt, dets):
    E = COCOEvalNP(gt, dets, params_aitod()).evaluate()
    return E.summarize(E.accumulate())["AP"]


def test_oracles_and_priors():
    gt = _gt()
    dets = _dets(gt)
    matched = D.match(gt, dets, 1500)
    assert len(matched) == len(dets)
    # 中心与尺寸都错时 AP 低；两个 oracle 各修一半；两者都修 = 完美
    ap0 = _ap(gt, dets)
    s, _ = D.make_variant("oracle_size", dets, matched, {}, 16, 0.3, 3)
    c, _ = D.make_variant("oracle_center", dets, matched, {}, 16, 0.3, 3)
    assert _ap(gt, s) > ap0 and _ap(gt, c) > ap0
    both, _ = D.make_variant("oracle_center", s, D.match(gt, s, 1500), {}, 16, 0.3, 3)
    assert abs(_ap(gt, both) - 1.0) < 1e-9
    ob, n = D.make_variant("oracle_both", dets, matched, {}, 16, 0.3, 3)
    assert n == len(dets) and abs(_ap(gt, ob) - 1.0) < 1e-9
    # oracle_size 不改中心
    for d0, d1 in zip(dets, s):
        b0, b1 = d0["bbox"], d1["bbox"]
        assert abs((b0[0] + b0[2] / 2) - (b1[0] + b1[2] / 2)) < 1e-9
    # 类别先验 = 先验 gt 中小目标的 log 中位数；中心不变
    pri = D.class_priors(gt, 16)
    assert abs(pri[1][0] - np.log(6.0)) < 1e-12 and pri[1][2] == 8
    cp, n = D.make_variant("class_prior", dets, matched, pri, 16, 0.3, 3)
    assert n == len(dets) and all(abs(d["bbox"][2] - 6.0) < 1e-9 for d in cp)
    # 同图共识：每图 4 个同类预测，同伴 3 个 ≥ min_peers，尺寸换成同伴中位数（这里都是 7.2）
    ic, n = D.make_variant("image_consensus", dets, matched, pri, 16, 0.3, 3)
    assert n == len(dets) and all(abs(d["bbox"][2] - 7.2) < 1e-9 for d in ic)
    ic4, n4 = D.make_variant("image_consensus", dets, matched, pri, 16, 0.3, 4)
    assert n4 == 0
    # 尺寸信息：gt 尺寸全相同 → var_prior 为 0，ratio 为 None
    si = D.size_information(dets, matched, params_aitod(), gt)
    assert si["verytiny"]["n"] == 8 and si["verytiny"]["ratio_w"] is None


if __name__ == "__main__":
    test_oracles_and_priors()
    print("PASS test_oracles_and_priors")
