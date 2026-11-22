"""experiments/label_versions.py 的单元测试（CPU，合成小例子）。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.np_cocoeval import COCOEvalNP, params_aitod  # noqa: E402
from experiments import label_versions as L  # noqa: E402


def _ver(img_ids, cat_ids, boxes):
    return dict(images=[dict(id=i, file_name=f"f{k}.png", width=100, height=100) for k, i in enumerate(img_ids)],
                categories=[dict(id=c, name=n) for n, c in cat_ids.items()],
                annotations=[dict(id=k + 1, image_id=img_ids[im], category_id=cat_ids[cn], bbox=b,
                                  area=b[2] * b[3], iscrowd=0) for k, (im, cn, b) in enumerate(boxes)])


def test_mapping_and_agreement():
    boxes_b = [(0, "car", [10.0, 10.0, 6.0, 6.0]), (0, "ship", [50.0, 50.0, 12.0, 12.0]), (1, "car", [20.0, 20.0, 6.0, 6.0])]
    # A：不同的 image id 与 category id；第 1 个框相同，第 2 个平移 1 px，第 3 个缺失
    boxes_a = [(0, "car", [10.0, 10.0, 6.0, 6.0]), (0, "ship", [51.0, 50.0, 12.0, 12.0])]
    B = _ver([0, 1], {"car": 5, "ship": 3}, boxes_b)
    A = _ver([100, 101], {"car": 1, "ship": 2}, boxes_a)
    preds, mi, mc = L.to_b_space(A, B)
    assert mi == 0 and mc == []
    assert {(p["image_id"], p["category_id"]) for p in preds} == {(0, 5), (0, 3)}
    ag = L.agreement(preds, B, params_aitod())
    vt = ag["verytiny"]                    # 两个 6×6 框（面积 36 < 64）
    assert vt["n_b"] == 2 and vt["n_matched"] == 1 and vt["identical_frac"] == 1.0 and vt["hit75"] == 0.5
    sm = ag["tiny"]                        # 12×12（面积 144，8–16 档）
    assert sm["n_matched"] == 1 and sm["identical_frac"] == 0.0 and abs(sm["center_err_median_px"] - 1.0) < 1e-9
    # 当作预测送进评测：完全相同的框在该档 AP 应为 1/2 的召回上限
    E = COCOEvalNP(B, preds, params_aitod()).evaluate()
    m = E.summarize(E.accumulate())
    assert 0 < m["AP_verytiny"] < 1


if __name__ == "__main__":
    test_mapping_and_agreement()
    print("PASS test_mapping_and_agreement")
