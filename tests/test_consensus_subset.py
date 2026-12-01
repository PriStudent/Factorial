"""H14-B section 13.3: tests for consensus_subset (streaming parser + per-box filter)."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.quant.consensus_subset import consensus_filter, group_predictions_by_image, has_match, stream_predictions


def _write_preds(tmpdir, name, items):
    p = os.path.join(tmpdir, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(items, f)
    return p


def test_streaming_parser_filters_by_score_and_preserves_bbox():
    with tempfile.TemporaryDirectory() as d:
        items = [
            {"image_id": 1, "bbox": [10.0, 20.0, 5.0, 4.0], "score": 0.9},   # keep
            {"image_id": 1, "bbox": [0.0, 0.0, 1.0, 1.0], "score": 0.1},     # drop
            {"image_id": 2, "bbox": [100.0, 50.0, 8.0, 6.0], "score": 0.3},  # keep (boundary)
        ]
        p = _write_preds(d, "pa.json", items)
        kept = list(stream_predictions(p, 0.3))
        assert len(kept) == 2
        assert kept[0] == (1, [10.0, 20.0, 15.0, 24.0], 0.9)
        assert kept[1] == (2, [100.0, 50.0, 108.0, 56.0], 0.3)


def test_has_match_iou_threshold():
    pred = np.array([[10, 20, 20, 30], [100, 100, 200, 200]], float)
    assert has_match((10, 20, 20, 30), pred, 0.5) is True
    assert has_match((10, 20, 20, 30), pred, 1.0) is True    # exact overlap gives IoU 1
    assert has_match((50, 50, 60, 60), pred, 0.5) is False
    pred_partial = np.array([[10, 20, 15, 25]], float)       # IoU = 25/100 = 0.25
    assert has_match((10, 20, 20, 30), pred_partial, 0.5) is False
    assert has_match((10, 20, 20, 30), pred_partial, 0.2) is True


def _gt(images, anns):
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "a"}]}


def test_all_overlap_keeps_everything():
    gt = _gt([{"id": 0, "file_name": "a"}, {"id": 1, "file_name": "b"}],
             [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [10.0, 20.0, 10.0, 10.0]},
              {"id": 1, "image_id": 1, "category_id": 1, "bbox": [30.0, 40.0, 10.0, 10.0]}])
    pa = {0: np.array([[10, 20, 20, 30]], float), 1: np.array([[30, 40, 40, 50]], float)}
    pb = {0: np.array([[10, 20, 20, 30]], float), 1: np.array([[30, 40, 40, 50]], float)}
    out, st = consensus_filter(gt, pa, pb, 0.5)
    assert st["n_gt_total"] == 2 and st["n_gt_in_both"] == 2
    assert len(out["annotations"]) == 2 and len(out["images"]) == 2


def test_no_overlap_drops_all():
    gt = _gt([{"id": 0, "file_name": "a"}],
             [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [10.0, 20.0, 10.0, 10.0]}])
    pa = {0: np.array([[100, 200, 110, 210]], float)}
    pb = {0: np.array([[100, 200, 110, 210]], float)}
    out, st = consensus_filter(gt, pa, pb, 0.5)
    assert st["n_gt_in_a"] == 0 and st["n_gt_in_b"] == 0 and st["n_gt_in_both"] == 0
    assert out["annotations"] == [] and out["images"] == []


def test_single_side_overlap_drops_it():
    gt = _gt([{"id": 0, "file_name": "a"}],
             [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [10.0, 20.0, 10.0, 10.0]},
              {"id": 1, "image_id": 0, "category_id": 1, "bbox": [50.0, 60.0, 10.0, 10.0]}])
    pa = {0: np.array([[10, 20, 20, 30]], float)}                 # matches first only
    pb = {0: np.array([[50, 60, 60, 70]], float)}                 # matches second only
    out, st = consensus_filter(gt, pa, pb, 0.5)
    assert st["n_gt_in_a"] == 1 and st["n_gt_in_b"] == 1 and st["n_gt_in_both"] == 0
    assert out["annotations"] == [] and out["images"] == []


def test_preserved_ids_and_structure():
    gt = _gt([{"id": 7, "file_name": "a.png", "width": 800, "height": 800},
              {"id": 9, "file_name": "b.png", "width": 800, "height": 800}],
             [{"id": 42, "image_id": 7, "category_id": 3, "bbox": [10.0, 20.0, 10.0, 10.0]},
              {"id": 43, "image_id": 9, "category_id": 5, "bbox": [10.0, 20.0, 10.0, 10.0]}])
    gt["categories"] = [{"id": 3, "name": "c"}, {"id": 5, "name": "d"}]
    pa = {7: np.array([[10, 20, 20, 30]], float)}
    pb = {7: np.array([[10, 20, 20, 30]], float)}
    out, _ = consensus_filter(gt, pa, pb, 0.5)
    assert [a["id"] for a in out["annotations"]] == [42]
    assert [a["image_id"] for a in out["annotations"]] == [7]
    assert [a["category_id"] for a in out["annotations"]] == [3]
    assert [im["id"] for im in out["images"]] == [7]
    assert out["categories"] == gt["categories"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
