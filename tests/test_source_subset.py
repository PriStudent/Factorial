"""H14-B section 13.8: source-based GT filter."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.quant.source_subset import filter_by_source


def _gt(images, anns):
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "a"}]}


def test_non_lattice_subset_keeps_dota_dior_airbus_only():
    gt = _gt([{"id": 0, "file_name": "100__0_1800.png"},                # xview
              {"id": 1, "file_name": "0000001_03499_d_0000006__1120_280.png"},  # visdrone
              {"id": 2, "file_name": "P0001__1.0__0___0.png"},          # dota
              {"id": 3, "file_name": "23449.png"},                      # dior
              {"id": 4, "file_name": "000155de5__0_0.png"}],            # airbus
             [{"id": k, "image_id": k, "category_id": 1, "bbox": [0.0, 0.0, 1.0, 1.0]} for k in range(5)])
    out, st = filter_by_source(gt, {"dota", "dior", "airbus"})
    assert [im["id"] for im in out["images"]] == [2, 3, 4]
    assert [a["image_id"] for a in out["annotations"]] == [2, 3, 4]
    assert st["n_images_kept"] == 3 and st["n_annotations_kept"] == 3
    assert st["images_per_source_total"]["xview"] == 1 and st["images_per_source_total"]["dota"] == 1
    assert st["images_per_source_kept"]["xview"] == 0 and st["images_per_source_kept"]["dota"] == 1


def test_all_annotations_on_kept_images_survive():
    # multi-ann images: filter never drops any annotation on a kept image
    gt = _gt([{"id": 0, "file_name": "P0001__0_0.png"},                 # dota, keep
              {"id": 1, "file_name": "100__0_1800.png"}],                # xview, drop
             [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [0.0, 0.0, 5.0, 5.0]},
              {"id": 1, "image_id": 0, "category_id": 1, "bbox": [10.0, 10.0, 5.0, 5.0]},
              {"id": 2, "image_id": 0, "category_id": 1, "bbox": [20.0, 20.0, 5.0, 5.0]},
              {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0.0, 0.0, 5.0, 5.0]}])
    out, _ = filter_by_source(gt, {"dota"})
    assert len(out["annotations"]) == 3 and all(a["image_id"] == 0 for a in out["annotations"])


def test_categories_and_other_top_level_keys_preserved():
    gt = _gt([{"id": 0, "file_name": "P0001__0_0.png"}],
             [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [0.0, 0.0, 5.0, 5.0]}])
    gt["info"] = {"version": "2.0"}
    gt["licenses"] = [{"id": 1, "name": "demo"}]
    out, _ = filter_by_source(gt, {"dota"})
    assert out["info"] == gt["info"] and out["licenses"] == gt["licenses"] and out["categories"] == gt["categories"]


def test_empty_subset_returns_empty_but_structured():
    gt = _gt([{"id": 0, "file_name": "100__0_1800.png"}],               # xview only
             [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [0.0, 0.0, 5.0, 5.0]}])
    out, st = filter_by_source(gt, {"dota"})
    assert out["images"] == [] and out["annotations"] == [] and st["n_annotations_kept"] == 0
    assert out["categories"] == gt["categories"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
