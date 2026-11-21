"""Dome-DETR 适配器（NWDHungarianMatcher）的真实运行检查：需要 PyTorch 与 third_party/Dome-DETR。
没有它们时输出 SKIP，不算通过。"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DOME = os.path.join(ROOT, "third_party", "Dome-DETR")
sys.path.insert(0, DOME)
sys.path.insert(0, ROOT)

try:
    import torch
    import geophys.adapters.dome_detr.matcher_nwd as M
    from src.zoo.dome.matcher import HungarianMatcher
    OK = True
except Exception as e:  # noqa: BLE001
    print("SKIP 适配器测试：", repr(e))
    OK = False


def _batch(seed=0, bs=2, nq=40, nc=3):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(bs, nq, nc, generator=g)
    cxcy = torch.rand(bs, nq, 2, generator=g) * 0.8 + 0.1
    wh = torch.rand(bs, nq, 2, generator=g) * 0.05 + 0.005
    outputs = {"pred_logits": logits, "pred_boxes": torch.cat([cxcy, wh], -1)}
    targets = []
    for n in (7, 0):
        c = torch.rand(n, 2, generator=g) * 0.8 + 0.1
        w = torch.rand(n, 2, generator=g) * 0.05 + 0.005
        targets.append({"boxes": torch.cat([c, w], -1), "labels": torch.randint(0, nc, (n,), generator=g),
                        "orig_size": torch.tensor([800, 800])})
    return outputs, targets


def test_nwd_matcher_zero_weight_equals_base():
    if not OK:
        return
    wd = {"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}
    base = HungarianMatcher(wd, use_focal_loss=True)
    new = M.NWDHungarianMatcher({**wd, "cost_nwd": 0}, use_focal_loss=True)
    o, t = _batch()
    ib, inn = base(o, t)["indices"], new(o, t)["indices"]
    for (a, b), (c, d) in zip(ib, inn):
        assert a.tolist() == c.tolist() and b.tolist() == d.tolist()


def test_nwd_matcher_runs_and_is_valid_assignment():
    if not OK:
        return
    wd = {"cost_class": 2, "cost_bbox": 5, "cost_giou": 2, "cost_nwd": 2}
    new = M.NWDHungarianMatcher(wd, use_focal_loss=True)
    o, t = _batch(1)
    idx = new(o, t)["indices"]
    assert len(idx) == 2
    assert len(idx[0][0]) == 7 and len(set(idx[0][0].tolist())) == 7 and sorted(idx[0][1].tolist()) == list(range(7))
    assert len(idx[1][0]) == 0


def test_nwd_term_changes_assignment_when_it_should():
    """把一个预测框放到目标框上，NWD 权重很大时必须选中它。"""
    if not OK:
        return
    wd = {"cost_class": 0, "cost_bbox": 0, "cost_giou": 1e-6, "cost_nwd": 10}
    new = M.NWDHungarianMatcher(wd, use_focal_loss=True)
    o, t = _batch(2)
    t[0]["boxes"] = t[0]["boxes"][:1]; t[0]["labels"] = t[0]["labels"][:1]
    o["pred_boxes"][0, 17] = t[0]["boxes"][0]
    i, j = new(o, t)["indices"][0]
    assert i.tolist() == [17] and j.tolist() == [0]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        try:
            f()
            print("PASS" if OK else "SKIP", f.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {f.__name__}: {e!r}")
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    sys.exit(1 if failed else 0)
