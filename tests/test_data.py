"""数据转换脚本的测试。可用 pytest 运行，也可直接 `python tests/test_data.py`。

VisDrone 的一致性测试会调用第三方原脚本（Dome-DETR 与 BUTR 的 tools/dataset/visdrone2coco.py）；
找不到第三方仓库时跳过。仓库位置默认 third_party/<名>，可用环境变量 DOME_DIR、BUTR_DIR 指定。
"""
import importlib.util
import json
import os
import sys
import tempfile
import types
from collections import Counter

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts", "data"))
sys.path.insert(0, ROOT)

import irstd_to_coco  # noqa: E402
import merge_coco  # noqa: E402
import visdrone_to_coco  # noqa: E402

SKIPPED = []


# ---------------- 红外：掩膜 → 框 ----------------
def test_mask_components_8_connectivity():
    m = np.zeros((20, 20), np.uint8)
    m[2, 2] = m[3, 3] = 255          # 只在对角相邻：8 连通下是 1 个目标
    m[10:12, 10:13] = 255            # 一个 2×3 的块
    m[10, 15] = 255                  # 与上一块隔开一列：另一个目标
    boxes = irstd_to_coco.mask_to_boxes(m)
    assert [b[:4] for b in boxes] == [(2, 2, 2, 2), (10, 10, 3, 2), (15, 10, 1, 1)], boxes
    assert [b[4] for b in boxes] == [2, 6, 1]
    assert boxes[0][5] == (2.5, 2.5) and boxes[1][5] == (11.0, 10.5), [b[5] for b in boxes]   # 像素索引均值


def test_irstd_convert_and_mismatch_policy():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/images"); os.makedirs(f"{d}/masks"); os.makedirs(f"{d}/img_idx")
        Image.fromarray(np.zeros((16, 24), np.uint8)).save(f"{d}/images/a.png")
        mk = np.zeros((16, 24), np.uint8); mk[4:6, 7:10] = 255
        Image.fromarray(mk).save(f"{d}/masks/a.png")
        Image.fromarray(np.zeros((10, 10), np.uint8)).save(f"{d}/images/b.png")
        Image.fromarray(np.zeros((20, 20), np.uint8)).save(f"{d}/masks/b.png")   # 尺寸不一致
        open(f"{d}/img_idx/t.txt", "w").write("a\nb\n")
        try:
            irstd_to_coco.convert(d, "images", "masks", "img_idx/t.txt", "", ".png", 127, "x")
            raise AssertionError("尺寸不一致时应报错")
        except ValueError:
            pass
        coco, _ = irstd_to_coco.convert(d, "images", "masks", "img_idx/t.txt", "", ".png", 127, "x", True)
        assert coco["info"]["resized_masks"] == ["b"]
        assert coco["annotations"][0]["bbox"] == [7, 4, 3, 2] and coco["annotations"][0]["area"] == 6


# ---------------- 合并 ----------------
def test_merge_reindexes_and_rejects_duplicates():
    with tempfile.TemporaryDirectory() as d:
        cats = [{"id": 1, "name": "c"}]
        a = {"images": [{"id": 7, "file_name": "x.jpg"}], "annotations": [{"id": 3, "image_id": 7}], "categories": cats}
        b = {"images": [{"id": 7, "file_name": "x.jpg"}], "annotations": [{"id": 3, "image_id": 7}], "categories": cats}
        json.dump(a, open(f"{d}/a.json", "w")); json.dump(b, open(f"{d}/b.json", "w"))
        try:
            merge_coco.merge([f"{d}/a.json", f"{d}/b.json"], ["", ""])
            raise AssertionError("file_name 重复时应报错")
        except ValueError:
            pass
        m = merge_coco.merge([f"{d}/a.json", f"{d}/b.json"], ["train/", "val/"])
        assert [i["id"] for i in m["images"]] == [1, 2]
        assert [(x["id"], x["image_id"]) for x in m["annotations"]] == [(1, 1), (2, 2)]


# ---------------- VisDrone：与原脚本逐条比对 ----------------
def _fake_visdrone(root, split):
    sd = os.path.join(root, f"VisDrone2019-DET-{split}")
    os.makedirs(f"{sd}/annotations"); os.makedirs(f"{sd}/images")
    rng = np.random.default_rng(len(split))
    for k in range(4):
        stem = f"{split}_{k:03d}"
        Image.fromarray(rng.integers(0, 255, (40 + k, 60, 3), dtype=np.uint8)).save(f"{sd}/images/{stem}.jpg")
        lines = []
        for c in [0, 1, 4, 11, 10, 0]:
            x, y = rng.integers(0, 30, 2)
            lines.append(f"{x},{y},{rng.integers(1, 9)},{rng.integers(1, 9)},1,{c},0,0")
        lines[-1] += ","                         # 原数据中存在的行尾逗号
        open(f"{sd}/annotations/{stem}.txt", "w").write("\n".join(lines) + "\n")


def _load_upstream(path, name):
    if "tqdm" not in sys.modules:
        try:
            import tqdm  # noqa: F401
        except ImportError:                      # 原脚本依赖 tqdm；仅用于测试的替身
            sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda x, *a, **k: x)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _by_file(coco):
    fn = {i["id"]: i["file_name"] for i in coco["images"]}
    out = {}
    for a in coco["annotations"]:
        key = (tuple(a["bbox"]), a["category_id"], a.get("iscrowd", 0), a.get("ignore", None))
        out.setdefault(fn[a["image_id"]], Counter())[key] += 1
    return out


def test_visdrone_matches_upstream_scripts():
    dome = os.environ.get("DOME_DIR", os.path.join(ROOT, "third_party", "Dome-DETR"))
    butr = os.environ.get("BUTR_DIR", os.path.join(ROOT, "third_party", "BUTR"))
    pd, pb = (os.path.join(x, "tools", "dataset", "visdrone2coco.py") for x in (dome, butr))
    if not (os.path.exists(pd) and os.path.exists(pb)):
        SKIPPED.append("test_visdrone_matches_upstream_scripts（未找到第三方原脚本）")
        return
    with tempfile.TemporaryDirectory() as d:
        for sp in ("train", "val", "test"):
            _fake_visdrone(d, sp)
        os.makedirs(f"{d}/out_dome"); os.makedirs(f"{d}/out_butr")
        try:
            import cv2  # noqa: F401
        except ImportError:
            SKIPPED.append("test_visdrone_matches_upstream_scripts（原脚本依赖 cv2，未安装）")
            return
        _load_upstream(pd, "dome_v2c").convert_to_cocodetection(d, f"{d}/out_dome")
        _load_upstream(pb, "butr_v2c").convert_to_cocodetection(d, f"{d}/out_butr")
        for sp in ("train", "val"):
            up = json.load(open(f"{d}/out_dome/VisDrone2019-DET_{sp}_coco.json"))
            ours = visdrone_to_coco.convert(f"{d}/VisDrone2019-DET-{sp}", "dome")
            assert _by_file(up) == _by_file(ours), f"dome 协议 {sp} 不一致"
        for sp in ("train", "val", "test"):
            up = json.load(open(f"{d}/out_butr/VisDrone2019-DET_{sp}_coco.json"))
            ours = visdrone_to_coco.convert(f"{d}/VisDrone2019-DET-{sp}", "butr")
            # BUTR 原脚本不写 ignore 字段；比较时统一为 None
            up_n = {k: Counter({(b, c, i, None): n for (b, c, i, _), n in v.items()}) for k, v in _by_file(up).items()}
            assert up_n == _by_file(ours), f"butr 协议 {sp} 不一致"
        n0 = sum(1 for a in visdrone_to_coco.convert(f"{d}/VisDrone2019-DET-train", "dome")["annotations"]
                 if a["category_id"] == 0)
        assert n0 > 0, "测试样本应包含类别 0，以覆盖两种协议的差异"


# ---------------- 视图链接 ----------------
def test_views_build_idempotent_and_detect_dangling():
    import make_views
    spec = {"views": {"v": {"root": "views/v", "links": [
        {"type": "file", "dst": "ann/x.json", "src": "coco/d/annotations/trainval.json"},
        {"type": "dir_files", "dst": "train", "src": "coco/d/images/trainval"}]}}}
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/coco/d/annotations"); os.makedirs(f"{d}/coco/d/images/trainval")
        open(f"{d}/coco/d/annotations/trainval.json", "w").write("{}")
        for f in ("a.png", "b.png"):
            open(f"{d}/coco/d/images/trainval/{f}", "w").write("x")
        assert make_views.build(d, spec) == (3, [])
        assert make_views.build(d, spec) == (0, [])           # 重复运行不报错、不重建
        assert make_views.build(d, spec, check=True)[1] == []
        os.remove(f"{d}/coco/d/images/trainval/b.png")
        errs = make_views.build(d, spec, check=True)[1]
        assert len(errs) == 1 and "b.png" in errs[0], errs     # 源文件被删 → 链接悬空必须报出
        missing = {"views": {"m": {"root": "views/m", "links": [{"type": "dir", "dst": "x", "src": "nope"}]}}}
        assert make_views.build(d, missing)[1], "源不存在时必须报错"


# ---------------- SODA-D 切图配置 ----------------
def test_sodad_split_configs():
    import make_sodad_split_configs as m
    tpl = {"nproc": 10, "mode": "train", "oriImgDir": "", "oriAnnDir": "", "patchH": 800,
           "stepSzH": 150, "interAreaIgnThr": 0.40, "splDir": ""}
    a = m.make(tpl, "/r", "/o", "val", False)
    b = m.make(tpl, "/r", "/o", "test", True)
    assert a["mode"] == "val" and a["oriImgDir"] == "/r/Images" and b["oriImgDir"] == "/r/Images/test"
    assert a["splDir"] == b["splDir"] == "/o/split"           # 三个划分共用 splDir（sodad_split.py:64-65）
    assert a["patchH"] == 800 and a["stepSzH"] == 150 and a["interAreaIgnThr"] == 0.40
    try:
        m.make({"mode": "x"}, "/r", "/o", "val", False)
        raise AssertionError("模板缺字段时应报错")
    except KeyError:
        pass



def test_make_probe_deterministic_subset():
    """H10 训练图像探针：确定性、是输入的子集、标注随图像筛选、id 与框不变。"""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "data"))
    import make_probe
    coco = dict(images=[dict(id=i, file_name=f"{i}.png") for i in range(50, 0, -1)],
                annotations=[dict(id=100 + i, image_id=i, bbox=[1.0, 2.0, 3.0, 4.0], category_id=1) for i in range(1, 51)],
                categories=[dict(id=1, name="c")])
    a, b, c = make_probe.probe(coco, 7, 0), make_probe.probe(coco, 7, 0), make_probe.probe(coco, 7, 1)
    ids = {im["id"] for im in a["images"]}
    assert ids == {im["id"] for im in b["images"]} and len(ids) == 7
    assert ids != {im["id"] for im in c["images"]}
    assert {x["image_id"] for x in a["annotations"]} == ids and all(x["id"] == 100 + x["image_id"] for x in a["annotations"])
    # 与 make_holdout 同一抽取方式：排序后 default_rng(seed) 置换取前 n
    import numpy as np
    srt = sorted(range(1, 51))
    assert ids == {srt[i] for i in np.random.default_rng(0).permutation(50)[:7]}

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        try:
            f()
            print(("SKIP " if any(f.__name__ in s for s in SKIPPED) else "PASS ") + f.__name__)
        except AssertionError as e:
            failed += 1
            print(f"FAIL {f.__name__}: {e}")
    for s in SKIPPED:
        print("SKIP", s)
    print(f"\n{len(fns) - failed}/{len(fns)} 通过（含跳过 {len(SKIPPED)} 项）")
    sys.exit(1 if failed else 0)
