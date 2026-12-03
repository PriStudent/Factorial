"""统一评测器的测试。可直接 `python tests/test_eval.py`。

核心测试：把官方 cocoeval.py 原文件（cocodataset/cocoapi 与 jwwangchn/cocoapi-aitod）当作“真值实现”加载，
只把它依赖的 C 扩展 mask.iou 换成 eval.np_cocoeval.box_iou（box_iou 本身另有手算测试），
然后在随机生成的、含 crowd / 重复检测 / 同分 / 跨尺寸档的数据上逐元素比较 precision 与 recall。
原文件位置：环境变量 COCOAPI_DIR、COCOAPI_AITOD_DIR（克隆根目录）；找不到则跳过该项（会显示 SKIP）。
"""
import importlib.util
import os
import sys
import types

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from eval import extras, np_cocoeval as ne  # noqa: E402

SKIPPED = []


# ---------------- box_iou 手算 ----------------
def test_box_iou_hand():
    d = [[0, 0, 2, 2], [1, 1, 2, 2]]
    g = [[0, 0, 2, 2], [1, 0, 2, 2]]
    iou = ne.box_iou(d, g, [0, 1])
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[1, 0], 1 / 7)          # 交 1，并 4+4-1
    assert np.isclose(iou[0, 1], 2 / 4)          # crowd：交 2 / 检测面积 4
    assert np.isclose(iou[1, 1], 2 / 4)


# ---------------- 随机数据 ----------------
def make_data(seed, n_img=12, cats=(1, 2, 3), small=True):
    rng = np.random.default_rng(seed)
    images = [{"id": i + 1, "file_name": f"{i}.png", "width": 200, "height": 200} for i in range(n_img)]
    anns, dets = [], []
    for im in images:
        for _ in range(rng.integers(0, 9)):
            s = rng.uniform(2, 40) if small else rng.uniform(5, 150)
            w, h = s * rng.uniform(.6, 1.4), s * rng.uniform(.6, 1.4)
            x, y = rng.uniform(0, 150, 2)
            c = int(rng.choice(cats))
            crowd = int(rng.random() < .1)
            anns.append({"id": len(anns) + 1, "image_id": im["id"], "category_id": c, "bbox": [x, y, w, h],
                         "area": w * h * rng.uniform(.7, 1.0), "iscrowd": crowd})
            for _ in range(rng.integers(0, 3)):       # 0–2 个抖动检测（含重复检测）
                j = rng.normal(0, .15 * s, 4)
                dets.append({"image_id": im["id"], "category_id": c if rng.random() < .9 else int(rng.choice(cats)),
                             "bbox": [x + j[0], y + j[1], max(.5, w + j[2]), max(.5, h + j[3])],
                             "score": float(np.round(rng.random(), 1))})      # 四舍五入制造同分
        for _ in range(rng.integers(0, 4)):            # 纯背景误检
            x, y = rng.uniform(0, 180, 2)
            dets.append({"image_id": im["id"], "category_id": int(rng.choice(cats)),
                         "bbox": [x, y, rng.uniform(2, 20), rng.uniform(2, 20)], "score": float(rng.random())})
    gt = {"images": images, "annotations": anns, "categories": [{"id": c, "name": str(c)} for c in cats]}
    return gt, dets


# ---------------- 加载官方 cocoeval.py ----------------
def load_reference(pkg_dir, name):
    mask = types.ModuleType(f"{name}.mask")

    def iou(d, g, iscrowd):
        return ne.box_iou(d, g, iscrowd) if len(d) and len(g) else []
    mask.iou = iou
    pkg = types.ModuleType(name)
    pkg.__path__ = [pkg_dir]
    sys.modules[name], sys.modules[f"{name}.mask"] = pkg, mask
    mods = {}
    for sub in ("coco", "cocoeval"):
        spec = importlib.util.spec_from_file_location(f"{name}.{sub}", os.path.join(pkg_dir, f"{sub}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"{name}.{sub}"] = m
        spec.loader.exec_module(m)
        mods[sub] = m
    return mods["coco"].COCO, mods["cocoeval"].COCOeval


def run_reference(COCO, COCOeval, gt, dets, params):
    import contextlib
    import copy
    import io
    if not hasattr(np, "float"):       # 原文件使用已移除的 np.float（= 内置 float），仅为能运行而补回，不改变语义
        np.float = float
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = copy.deepcopy(gt)
        cg.createIndex()
        cd = cg.loadRes(copy.deepcopy(dets))
        E = COCOeval(cg, cd, "bbox")
        E.params.maxDets = list(params.maxDets)
        E.params.areaRng = list(params.areaRng)
        E.params.areaRngLbl = list(params.areaRngLbl)
        E.evaluate()
        E.accumulate()
    return E.eval["precision"], E.eval["recall"]


def _compare(env, sub, name, params_fn, small):
    base = os.environ.get(env)
    pkg = os.path.join(base, sub) if base else None
    if not pkg or not os.path.exists(os.path.join(pkg, "cocoeval.py")):
        SKIPPED.append(f"{name}（未设置 {env}）")
        return
    COCO, COCOeval = load_reference(pkg, name)
    for seed in range(6):
        gt, dets = make_data(seed, small=small)
        p = params_fn()
        P_ref, R_ref = run_reference(COCO, COCOeval, gt, dets, p)
        acc = ne.COCOEvalNP(gt, dets, params_fn()).evaluate().accumulate()
        assert P_ref.shape == acc["precision"].shape, (P_ref.shape, acc["precision"].shape)
        assert np.allclose(P_ref, acc["precision"], atol=1e-12), f"{name} seed {seed} precision 不一致"
        assert np.allclose(R_ref, acc["recall"], atol=1e-12), f"{name} seed {seed} recall 不一致"


def test_matches_official_cocoapi():
    _compare("COCOAPI_DIR", "PythonAPI/pycocotools", "ref_cocoapi", ne.Params, small=False)


def test_matches_official_cocoapi_aitod_params():
    _compare("COCOAPI_AITOD_DIR", "aitodpycocotools/aitodpycocotools", "ref_aitod", ne.params_aitod, small=True)


def test_visdrone_params_vs_cocoapi():
    _compare("COCOAPI_DIR", "PythonAPI/pycocotools", "ref_cocoapi_vis", ne.params_visdrone, small=False)


def test_break_rule_hand():
    # 随机数据几乎触发不到的规则：检测已匹配到非忽略 gt 后，遇到 IoU 更高的忽略（crowd）gt 应停止，而不是改配给它
    gt = {"images": [{"id": 1}], "categories": [{"id": 1, "name": "a"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0},
                          {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 6], "area": 60, "iscrowd": 1}]}
    dets = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 6], "score": .9}]   # 与 A 的 IoU 0.6，与 crowd 的 IoF 1.0
    s = ne.COCOEvalNP(gt, dets).evaluate().summarize()
    assert abs(s["AP50"] - 1.0) < 1e-9, s
    base = os.environ.get("COCOAPI_DIR")
    if base and os.path.exists(os.path.join(base, "PythonAPI/pycocotools/cocoeval.py")):
        COCO, COCOeval = load_reference(os.path.join(base, "PythonAPI/pycocotools"), "ref_cocoapi_hand")
        P, R = run_reference(COCO, COCOeval, gt, dets, ne.Params())
        assert np.allclose(P, ne.COCOEvalNP(gt, dets).evaluate().accumulate()["precision"])


def test_gt_id_zero():
    # AI-TOD-v2 的标注 id 从 0 开始；pycocotools 一系把 id 0 当成“未匹配”（P0-H0-20261028-145122-s0 的 FAIL 原因）
    gt, dets = make_data(1)
    gt0 = dict(gt, annotations=[dict(a, id=a["id"] - 1) for a in gt["annotations"]])     # id 从 0 开始
    p = ne.COCOEvalNP(gt, dets, ne.params_aitod()).evaluate().accumulate()["precision"]
    p0 = ne.COCOEvalNP(gt0, dets, ne.params_aitod()).evaluate().accumulate()["precision"]
    assert np.array_equal(p, p0), "NumPy 实现的结果不应依赖 gt id 的取值"
    try:
        import faster_coco_eval_aitod  # noqa: F401
    except ImportError:
        SKIPPED.append("faster_gt_id_zero（未安装 faster_coco_eval_aitod）")
        return
    import contextlib
    import io
    import json
    import tempfile
    from eval.evaluate import run_faster
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "gt0.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(gt0, f)
        with contextlib.redirect_stdout(io.StringIO()):
            pf, _, note, shift = run_faster(gt0, path, dets, ne.params_aitod(), aitod=True)
    assert note == "ok" and shift == 1, (note, shift)
    assert np.allclose(pf, p0, atol=1e-6), "id 平移后 faster 应与 NumPy 一致"


# ---------------- 不依赖外部实现的性质测试 ----------------
def test_perfect_detections_give_ap_1():
    gt, _ = make_data(3)
    gt["annotations"] = [dict(a, iscrowd=0) for a in gt["annotations"]]
    dets = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 1.0}
            for a in gt["annotations"]]
    s = ne.COCOEvalNP(gt, dets).evaluate().summarize()
    assert abs(s["AP"] - 1.0) < 1e-9 and abs(s["AP50"] - 1.0) < 1e-9, s


def test_unknown_image_rejected():
    gt, dets = make_data(0)
    try:
        ne.COCOEvalNP(gt, dets + [{"image_id": 999, "category_id": 1, "bbox": [0, 0, 1, 1], "score": .5}])
        raise AssertionError("应拒绝未知 image_id")
    except ValueError:
        pass


def test_restrict_pred_to_gt_drops_out_of_gt_predictions():
    # H14-B section 13.8: with --restrict-pred-to-gt, predictions on images absent from the GT are silently dropped and counted;
    # without it, COCOEvalNP must still raise. Here we exercise the filter logic in-process (same code path as eval.evaluate).
    gt, dets = make_data(0)
    gt_ids = {int(im["id"]) for im in gt["images"]}
    bad = {"image_id": 999, "category_id": 1, "bbox": [0, 0, 1, 1], "score": .5}
    kept = [d for d in dets + [bad] if int(d["image_id"]) in gt_ids]
    assert bad not in kept and len(kept) == len(dets) and len(dets) + 1 - len(kept) == 1
    ne.COCOEvalNP(gt, kept)                        # no exception after filtering


# ---------------- 附加指标 ----------------
def test_ignore_filter_matches_dome_definition():
    # Dome：IoF = 交集 / 检测面积（检测面积 clamp ≥ 1e-6），阈值 ≥ 0.5 即删除（F20）
    gt = {"images": [{"id": 1}], "categories": [{"id": 1, "name": "a"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 1, "ignore": 1},
                          {"id": 2, "image_id": 1, "category_id": 1, "bbox": [50, 50, 5, 5], "area": 25, "iscrowd": 0}]}
    dets = [{"image_id": 1, "category_id": 1, "bbox": [5, 0, 10, 10], "score": .9},     # IoF 0.5 → 删除
            {"image_id": 1, "category_id": 1, "bbox": [6, 0, 10, 10], "score": .8},     # IoF 0.4 → 保留
            {"image_id": 1, "category_id": 1, "bbox": [50, 50, 5, 5], "score": .7}]
    kept = extras.filter_ignore_regions(gt, dets, 0.5)
    assert [d["score"] for d in kept] == [.8, .7], kept


def test_localization_records_and_hit_curve():
    gt = {"images": [{"id": 1}], "categories": [{"id": 1, "name": "a"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 8, 8], "area": 64, "iscrowd": 0}]}
    dets = [{"image_id": 1, "category_id": 1, "bbox": [11, 10, 8, 8], "score": .9}]
    E = ne.COCOEvalNP(gt, dets, ne.params_aitod()).evaluate()
    rec = extras.localization_records(E, iou_match=0.1)
    assert len(rec) == 1 and np.isclose(rec[0]["iou"], 56 / 72) and rec[0]["size_bin"] == "tiny"
    assert np.isclose(rec[0]["dx"], 1.0) and np.isclose(rec[0]["dy"], 0) and np.isclose(rec[0]["dlogw"], 0)
    curve = extras.hit_curve(rec, n_gt={"tiny": 1}, thrs=[0.5, 0.75, 0.8])
    assert curve["tiny"] == [1.0, 1.0, 0.0], curve


def test_error_breakdown_counts():
    gt = {"images": [{"id": 1}], "categories": [{"id": 1, "name": "a"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 8, 8], "area": 64, "iscrowd": 0}]}
    dets = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 8, 8], "score": .9},     # 正确
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 8, 8], "score": .8},     # 重复
            {"image_id": 1, "category_id": 1, "bbox": [14, 10, 8, 8], "score": .7},     # IoU 1/3 < 0.5 → 定位错误
            {"image_id": 1, "category_id": 1, "bbox": [100, 100, 5, 5], "score": .6}]   # 背景
    b = extras.error_breakdown(gt, dets, score_thr=0.5)
    assert b == {"tp": 1, "duplicate": 1, "localization": 1, "background": 1, "missed": 0}, b


def test_paired_bootstrap_sign():
    gt, dets = make_data(5, n_img=30)
    good = ne.COCOEvalNP(gt, dets).evaluate()
    worse = ne.COCOEvalNP(gt, [dict(d, score=d["score"] * (0.3 if i % 2 else 1)) for i, d in enumerate(dets)]
                          + [{"image_id": im["id"], "category_id": 1, "bbox": [0, 0, 30, 30], "score": .99}
                             for im in gt["images"]]).evaluate()
    r = extras.paired_bootstrap(good, worse, metric="AP", n_boot=60, seed=0)
    assert r["delta"] > 0 and r["ci95"][0] <= r["delta"] <= r["ci95"][1], r
    same = extras.paired_bootstrap(good, good, metric="AP", n_boot=20, seed=0)
    assert same["delta"] == 0 and same["ci95"] == [0.0, 0.0], same


def _bootstrap_old(E1, E2, metric, n_boot, seed):
    """2026-11-22 之前 paired_bootstrap 的逐指标实现（原样保留作参考）。"""
    delta = E1.summarize()[metric] - E2.summarize()[metric]
    rng = np.random.default_rng(seed)
    ids = np.array(E1.img_ids)
    boots = []
    for _ in range(n_boot):
        s = ids[rng.integers(0, len(ids), len(ids))]
        boots.append(E1.summarize(E1.accumulate(s))[metric] - E2.summarize(E2.accumulate(s))[metric])
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(metric=metric, delta=float(delta), ci95=[float(lo), float(hi)],
                frac_le_0=float((boots <= 0).mean()), n_boot=n_boot, seed=seed)


def test_bootstrap_multi_identical():
    """多指标一次完成的实现与旧的逐指标实现逐位相同（同一 seed → 同一重采样序列）。"""
    gt, dets = make_data(7, n_img=25)
    E1 = ne.COCOEvalNP(gt, dets).evaluate()
    E2 = ne.COCOEvalNP(gt, [dict(d, score=d["score"] * (0.5 if i % 3 else 1)) for i, d in enumerate(dets)]).evaluate()
    ms = ["AP", "AP50", "AP75", "AP_small"]
    multi = extras.paired_bootstrap_multi(E1, E2, ms, n_boot=40, seed=3)
    for m in ms:
        assert multi[m] == _bootstrap_old(E1, E2, m, 40, 3), m
        assert extras.paired_bootstrap(E1, E2, metric=m, n_boot=40, seed=3) == multi[m]



def test_accumulate_vectorized_identical():
    """向量化 accumulate 与原循环逐位相同：全部图像、含重复的重采样、AI-TOD 参数、分数并列、空类别。"""
    rng = np.random.default_rng(11)
    for seed, params in ((5, None), (6, ne.params_aitod)):
        gt, dets = make_data(seed, n_img=30)
        dets = [dict(d, score=round(d["score"], 1)) for d in dets]          # 制造大量并列分数
        E = ne.COCOEvalNP(gt, dets, params()).evaluate() if params else ne.COCOEvalNP(gt, dets).evaluate()
        samples = [None] + [np.array(E.img_ids)[rng.integers(0, len(E.img_ids), len(E.img_ids))] for _ in range(5)]
        for s in samples:
            a, b = E.accumulate(s), E._accumulate_loop(s)
            assert np.array_equal(a["precision"], b["precision"]) and np.array_equal(a["recall"], b["recall"])
            assert E.summarize(a) == E.summarize(b)
    E = ne.COCOEvalNP(*make_data(8, n_img=6)[:1], []).evaluate()            # 没有任何检测
    a, b = E.accumulate(), E._accumulate_loop()
    assert np.array_equal(a["precision"], b["precision"]) and np.array_equal(a["recall"], b["recall"])



def test_last_maxdet_accumulator_identical():
    """LastMaxDetAccumulator 在 maxDets[-1] 列上与 accumulate 逐位相同，其余列为 -1；指标汇总相同。"""
    rng = np.random.default_rng(12)
    for seed, params in ((5, ne.Params), (6, ne.params_aitod), (9, ne.params_visdrone)):
        gt, dets = make_data(seed, n_img=30)
        dets = [dict(d, score=round(d["score"], 1)) for d in dets]
        E = ne.COCOEvalNP(gt, dets, params()).evaluate()
        F = ne.LastMaxDetAccumulator(E)
        samples = [None] + [np.array(E.img_ids)[rng.integers(0, len(E.img_ids), len(E.img_ids))] for _ in range(6)]
        for s in samples:
            a, b = F.accumulate(s), E.accumulate(s)
            assert np.array_equal(a["precision"][..., -1], b["precision"][..., -1])
            assert np.array_equal(a["recall"][..., -1], b["recall"][..., -1])
            assert (a["precision"][..., :-1] == -1).all()
            sa, sb = E.summarize(a), E.summarize(b)
            for k in sb:
                if not k.startswith("AR@") or k == f"AR@{E.p.maxDets[-1]}":
                    assert sa[k] == sb[k], k
    assert F.supports(["AP", "AP75", "AP_small", f"AR@{E.p.maxDets[-1]}"]) and not F.supports(["AP", "AR@1"])
    E = ne.COCOEvalNP(make_data(8, n_img=6)[0], []).evaluate()             # 没有任何检测
    a, b = ne.LastMaxDetAccumulator(E).accumulate(), E.accumulate()
    assert np.array_equal(a["precision"][..., -1], b["precision"][..., -1]) and np.array_equal(a["recall"][..., -1], b["recall"][..., -1])


def test_visdrone_sizebands_dataset():
    from eval.evaluate import DATASETS
    from eval.np_cocoeval import params_aitod, params_visdrone, params_visdrone_sizebands
    p = params_visdrone_sizebands()
    assert p.maxDets == params_visdrone().maxDets
    assert p.areaRng == params_aitod().areaRng and p.areaRngLbl == params_aitod().areaRngLbl
    assert DATASETS["visdrone_sizebands"][0] == DATASETS["visdrone"][0]
    assert DATASETS["visdrone_sizebands"][2:] == DATASETS["visdrone"][2:]


def test_ir_pd_rule():
    gt = {"images": [{"id": 1}], "categories": [{"id": 1, "name": "t"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 3, 3], "area": 9, "iscrowd": 0,
                           "centroid": [11.0, 11.0]},
                          {"id": 2, "image_id": 1, "category_id": 1, "bbox": [40, 40, 1, 1], "area": 1, "iscrowd": 0,
                           "centroid": [40.0, 40.0]}]}
    # 框中心（索引坐标）= x + w/2 - 0.5：第 1 个检测中心 (11, 11) 距 0；第 2 个 (43,40) 距 3 → 不算（严格 < 3）
    dets = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 3, 3], "score": .9},
            {"image_id": 1, "category_id": 1, "bbox": [43, 40, 1, 1], "score": .8},
            {"image_id": 1, "category_id": 1, "bbox": [90, 90, 2, 2], "score": .7}]
    r = extras.ir_pd(gt, dets, score_thr=0.5)
    assert r == {"Pd": 0.5, "targets": 2, "detected": 1, "false_per_image": 2.0}, r


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        n0 = len(SKIPPED)
        try:
            f()
            print(("SKIP " if len(SKIPPED) > n0 else "PASS ") + f.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {f.__name__}: {e}")
    for s in SKIPPED:
        print("SKIP", s)
    print(f"\n{len(fns) - failed}/{len(fns)} 通过（含跳过 {len(SKIPPED)} 项）")
    sys.exit(1 if failed else 0)
