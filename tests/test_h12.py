"""H12 精修头的测试（设计第 5 节列出的各项）。需要 PyTorch；Dome 骨干两项另需检查点与数据，缺少时 SKIP。"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch import nn  # noqa: E402

from experiments.h12 import build_samples as BS  # noqa: E402
from experiments.h12 import data as D  # noqa: E402
from experiments.h12 import geometry as G  # noqa: E402
from experiments.h12 import refine as R  # noqa: E402
from experiments.h12.model import BACKBONE_CHANNELS, BACKBONE_STRIDES, Refiner, sample_windows, grid_tensors  # noqa: E402

CKPT = os.path.join(ROOT, "outputs", "P0-H0-20261119-214639-s0", "ckpt", "best_stg2.pth")


def test_applies_threshold():
    b = np.array([[0, 0, 15.99, 15.99], [0, 0, 16, 16], [0, 0, 32, 7.9], [0, 0, 32, 8], [0, 0, 40, 6]])
    assert G.applies(b).tolist() == [True, False, True, False, True]      # sqrt(w·h)：15.99、16、15.9、16、15.5


def test_window_grid_geometry():
    b = np.array([[100.0, 200.0, 6.0, 4.0], [10.0, 20.0, 12.0, 12.0]])
    for c in (2, 3, 4):
        xs, ys = G.window_grid(b, c)
        S = np.maximum(16, c * np.sqrt(b[:, 2] * b[:, 3]))
        cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
        assert np.allclose(xs[:, 0], cx - S / 2 + 0.5 * S / 64) and np.allclose(xs[:, -1], cx + S / 2 - 0.5 * S / 64)
        assert np.allclose(ys.mean(axis=1), cy) and np.allclose(np.diff(xs, axis=1), (S / 64)[:, None])


def test_encode_decode_roundtrip():
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(0, 700, (50, 2)), rng.uniform(2, 15, (50, 2))]
    g = np.c_[p[:, :2] + rng.normal(0, 2, (50, 2)), p[:, 2:] * np.exp(rng.normal(0, 0.3, (50, 2)))]
    for c in (2, 3, 4):
        t = G.encode(p, g, c)
        assert np.allclose(G.decode(p, t, c, clip=None), g, atol=1e-9)


def test_decode_clip_limits():
    p = np.array([[100.0, 100.0, 8.0, 4.0]])
    c = 3
    S = max(16, c * np.sqrt(32))
    out = G.decode(p, np.array([[5.0, -5.0, 5.0, -5.0]]), c)
    cx, cy = out[0, 0] + out[0, 2] / 2, out[0, 1] + out[0, 3] / 2
    assert np.isclose(cx, 104 + 0.5 * S) and np.isclose(cy, 102 - 0.5 * S)
    assert np.isclose(out[0, 2], 8 * np.exp(0.5)) and np.isclose(out[0, 3], 4 * np.exp(-0.5))


def _np_bilinear_zero(f, x, y):
    """参考实现：f (C,H,W)，原图连续坐标→格点下标 x−0.5；越界的抽头取 0。"""
    C, H, W = f.shape
    px, py = x - 0.5, y - 0.5
    x0, y0 = int(np.floor(px)), int(np.floor(py))
    out = np.zeros(C)
    for yy, wy in ((y0, 1 - (py - y0)), (y0 + 1, py - y0)):
        for xx, wx in ((x0, 1 - (px - x0)), (x0 + 1, px - x0)):
            if 0 <= yy < H and 0 <= xx < W:
                out += wy * wx * f[:, yy, xx]
    return out


def test_sample_windows_matches_reference_bilinear():
    rng = np.random.default_rng(1)
    for stride in (1, 4, 8, 16, 32):
        H = W = 800 // stride
        f = rng.normal(size=(2, H, W))
        boxes = np.array([[3.0, 5.0, 10.0, 6.0], [790.0, 1.0, 8.0, 9.0], [400.3, 220.7, 5.0, 12.0]])   # 含越界窗口
        xs, ys = grid_tensors(boxes, 4, "cpu")
        got = sample_windows(torch.as_tensor(f), xs.double(), ys.double(), stride).numpy()
        for n in range(len(boxes)):
            for v in (0, 17, 63):
                for u in (0, 40, 63):
                    ref = _np_bilinear_zero(f, xs[n, u].item() / stride, ys[n, v].item() / stride)
                    assert np.allclose(got[n, :, v, u], ref, atol=1e-6), (stride, n, v, u)


def test_feat_and_pixel_windows_cover_same_region():
    """合成特征图：格子 k 的值 = 其覆盖区域中心的原图 x（或 y）坐标 (k+0.5)·s；窗口内部采样值应等于采样点的原图坐标，
    对像素（s=1）与骨干 4 个步长都一样 → 同一个窗口在原图上是同一块区域。"""
    boxes = np.array([[300.0, 410.0, 9.0, 7.0], [123.4, 567.8, 4.0, 14.0]])
    xs, ys = grid_tensors(boxes, 4, "cpu")
    for s in (1,) + BACKBONE_STRIDES:
        n = 800 // s
        k = (torch.arange(n, dtype=torch.float64) + 0.5) * s
        fmap = torch.stack([k[None, :].expand(n, n), k[:, None].expand(n, n)])     # 通道 0 = x，通道 1 = y
        got = sample_windows(fmap, xs.double(), ys.double(), s)
        assert torch.allclose(got[:, 0], xs.double()[:, None, :].expand(-1, 64, -1), atol=1e-9), s
        assert torch.allclose(got[:, 1], ys.double()[:, :, None].expand(-1, -1, 64), atol=1e-9), s


def test_feat_windows_non_square_image():
    """原图 800×788（AI-TOD-v2 有 7 张非 800×800）：Dome 把它 Resize 到 800×800 再进骨干，预测在原图坐标。
    feat 臂把窗口坐标乘 (800/W, 800/H) 后，在 800×800 输入的特征上采样到的“原图坐标”应等于像素窗口的采样点。"""
    W, H = 800, 788
    sx, sy = 800 / W, 800 / H
    boxes = np.array([[300.0, 410.0, 9.0, 7.0], [123.4, 567.8, 4.0, 14.0]])
    m = Refiner("feat", 4, 9)
    xs, ys = grid_tensors(boxes, 4, "cpu")
    for s in BACKBONE_STRIDES:
        n = 800 // s
        k = (torch.arange(n, dtype=torch.float32) + 0.5) * s
        fmap = torch.stack([k[None, :].expand(n, n) / sx, k[:, None].expand(n, n) / sy] + [torch.zeros(n, n)] * 62)  # 原图坐标
        red = [fmap if t == s else torch.zeros(64, 800 // t, 800 // t) for t in BACKBONE_STRIDES]
        w = m.windows(boxes, reduced=red, scale=(sx, sy))
        lvl = BACKBONE_STRIDES.index(s) * 64
        assert torch.allclose(w[:, lvl], xs[:, None, :].expand(-1, 64, -1), atol=1e-3), s
        assert torch.allclose(w[:, lvl + 1], ys[:, :, None].expand(-1, -1, 64), atol=1e-3), s


def test_box_arm_input_is_zero():
    m = Refiner("box", 3, 9)
    w = m.windows(np.array([[10.0, 10.0, 5.0, 5.0]] * 3), device="cpu")
    assert w.shape == (3, 3, 64, 64) and not w.any()
    assert D.MODE["box"] == "none" and D.ImageSet(["no/such/file.png"], "none")[0][1] is None     # box 臂不读图像


def test_zero_init_keeps_boxes():
    m = Refiner("head", 3, 9).eval()
    img = torch.rand(3, 800, 800)
    b = np.array([[100.0, 100.0, 6.0, 5.0]])
    with torch.no_grad():
        t = m(m.windows(b, image=img), torch.as_tensor(G.scalars(b, [0.5])), torch.tensor([1])).numpy()
    assert not t.any() and np.allclose(G.decode(b, t, 3), b)


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(3, ch, s, stride=s) for ch, s in zip(BACKBONE_CHANNELS, BACKBONE_STRIDES))

    def forward(self, x):
        return [c(x) for c in self.convs]


def _toy(tmp, n_img=3):
    from PIL import Image
    rng = np.random.default_rng(0)
    paths, rows = [], []
    for i in range(n_img):
        p = os.path.join(tmp, f"{i}.png")
        h = 788 if i == 1 else 800                                     # 一张非 800×800（与 AI-TOD-v2 的少数图像相同情形）
        Image.fromarray(rng.integers(0, 255, (h, 800, 3), dtype=np.uint8)).save(p)
        paths.append(p)
        for _ in range(4):
            pb = [*rng.uniform(50, 700, 2), *rng.uniform(3, 14, 2)]
            gb = [pb[0] + rng.normal(0, 1), pb[1] + rng.normal(0, 1), pb[2] * 1.1, pb[3] * 0.9]
            rows.append((i + 1, int(rng.integers(1, 9)), float(rng.uniform(0.1, 0.9)), pb, gb))
    s = dict(image_id=np.array([r[0] for r in rows]), category_id=np.array([r[1] for r in rows]),
             score=np.array([r[2] for r in rows], np.float32), pbox=np.array([r[3] for r in rows]), gbox=np.array([r[4] for r in rows]))
    return paths, s


def _train_once(arm, seed, paths, s, backbone=None):
    torch.manual_seed(seed)
    m = Refiner(arm, 3, 9)
    h = R.train(m, s, paths, lr=1e-3, epochs=2, batch_images=2, seed=seed, device=torch.device("cpu"),
                backbone=backbone, workers=0, amp=False, log=lambda _: None)
    return m, h


def test_train_deterministic_cpu():
    with tempfile.TemporaryDirectory() as tmp:
        paths, s = _toy(tmp)
        torch.manual_seed(123)
        bb = FakeBackbone().eval()
        for arm in ("head", "box", "feat"):
            m1, h1 = _train_once(arm, 0, paths, s, bb)
            m2, h2 = _train_once(arm, 0, paths, s, bb)
            m3, _ = _train_once(arm, 1, paths, s, bb)
            sd1, sd2, sd3 = m1.state_dict(), m2.state_dict(), m3.state_dict()
            assert all(torch.equal(sd1[k], sd2[k]) for k in sd1), arm
            assert h1["loss_per_epoch"] == h2["loss_per_epoch"], arm
            assert not all(torch.equal(sd1[k], sd3[k]) for k in sd1), arm
            assert h1["loss_per_epoch"][-1] < h1["loss_per_epoch"][0] or arm == "box", (arm, h1)


def test_arms_differ_only_in_input_layer():
    n = {arm: dict(Refiner(arm, 3, 9).named_parameters()) for arm in ("head", "box", "feat")}
    assert n["head"].keys() == n["box"].keys() and all(n["head"][k].shape == n["box"][k].shape for k in n["head"])
    extra = set(n["feat"]) - set(n["head"])
    assert extra and all(k.startswith("reduce.") for k in extra)
    diff = [k for k in n["head"] if n["head"][k].shape != n["feat"][k].shape]
    assert diff == ["net.conv.0.weight"], diff


def test_refine_only_changes_small_boxes():
    with tempfile.TemporaryDirectory() as tmp:
        paths, s = _toy(tmp, 2)
        m, _ = _train_once("head", 0, paths, s)
        dets = [dict(image_id=1, category_id=2, score=0.9, bbox=[100.0, 100.0, 6.0, 5.0]),
                dict(image_id=1, category_id=3, score=0.8, bbox=[200.0, 200.0, 20.0, 20.0]),
                dict(image_id=2, category_id=1, score=0.7, bbox=[300.0, 300.0, 16.0, 16.0]),
                dict(image_id=2, category_id=1, score=0.6, bbox=[400.0, 410.0, 3.0, 4.0])]
        fn = {1: "0.png", 2: "1.png"}
        new, st = R.refine(m, dets, fn, tmp, device=torch.device("cpu"), batch_images=1, amp=False)
        assert st["n_refined"] == 2 and len(new) == len(dets)
        for d, e in zip(dets, new):
            assert (d["image_id"], d["category_id"], d["score"]) == (e["image_id"], e["category_id"], e["score"])
        assert new[1]["bbox"] == dets[1]["bbox"] and new[2]["bbox"] == dets[2]["bbox"]
        assert new[0]["bbox"] != dets[0]["bbox"] and new[3]["bbox"] != dets[3]["bbox"]
        assert dets[0]["bbox"] == [100.0, 100.0, 6.0, 5.0]                     # 输入列表未被改写


def test_refine_skips_classes_the_head_has_not_seen():
    """Dome 有 9 个输出，AI-TOD-v2 只有 0–7；种子 1 的 test 预测里有 8 个 id 8 的框（2026-11-23，P2-H12-20261123-224334-s1 在这里崩溃）。
    n_cls 之外的类别不精修、不报错，并计数；其余照常。"""
    with tempfile.TemporaryDirectory() as tmp:
        paths, s = _toy(tmp, 2)
        m, _ = _train_once("head", 0, paths, s)
        dets = [dict(image_id=1, category_id=m.n_cls, score=0.9, bbox=[100.0, 100.0, 6.0, 5.0]),
                dict(image_id=1, category_id=2, score=0.9, bbox=[120.0, 100.0, 6.0, 5.0]),
                dict(image_id=2, category_id=m.n_cls + 1, score=0.9, bbox=[300.0, 300.0, 4.0, 4.0])]
        new, st = R.refine(m, dets, {1: "0.png", 2: "1.png"}, tmp, device=torch.device("cpu"), batch_images=1, amp=False)
        assert st["n_refined"] == 1 and st["n_skipped_unknown_class"] == 2, st
        assert new[0]["bbox"] == dets[0]["bbox"] and new[2]["bbox"] == dets[2]["bbox"] and new[1]["bbox"] != dets[1]["bbox"]


def test_build_samples_matched_small_only():
    gt = dict(images=[dict(id=1, file_name="a.png")], categories=[dict(id=1), dict(id=2)],
              annotations=[dict(id=1, image_id=1, category_id=1, bbox=[100, 100, 6, 6], iscrowd=0, area=36),
                           dict(id=2, image_id=1, category_id=1, bbox=[300, 300, 30, 30], iscrowd=0, area=900),
                           dict(id=3, image_id=1, category_id=2, bbox=[500, 500, 5, 5], iscrowd=0, area=25)])
    dets = [dict(image_id=1, category_id=1, score=0.9, bbox=[101, 101, 6, 6]),     # 匹配 gt1，小 → 样本
            dict(image_id=1, category_id=1, score=0.8, bbox=[100, 100, 6, 6]),     # gt1 已被占用 → 不是样本
            dict(image_id=1, category_id=1, score=0.7, bbox=[302, 302, 30, 30]),   # 匹配 gt2，但 ≥ 16 px → 不是样本
            dict(image_id=1, category_id=1, score=0.6, bbox=[500, 500, 5, 5]),     # 类别不同、无 gt → 不是样本
            dict(image_id=1, category_id=2, score=0.5, bbox=[520, 520, 5, 5])]     # 与 gt3 IoU 0 → 不是样本
    s, n_matched = BS.build(gt, dets, 1500)
    assert n_matched == 2 and s["pbox"].tolist() == [[101, 101, 6, 6]] and s["gbox"].tolist() == [[100, 100, 6, 6]]
    with tempfile.TemporaryDirectory() as tmp:
        D.save_samples(os.path.join(tmp, "s.npz"), s)
        z = D.load_samples(os.path.join(tmp, "s.npz"))
        assert all(np.array_equal(z[k], s[k]) for k in D.SAMPLE_KEYS)


def _dome_inputs():
    if not os.path.isfile(CKPT):
        return None
    img_dir, ann = D.split_paths("aitodv2", "holdout")
    tr_dir, tr_ann = D.split_paths("aitodv2", "train_sub")
    if not (os.path.isfile(ann) and os.path.isfile(tr_ann)):
        return None
    gt = json.load(open(ann, encoding="utf-8"))
    odd = [im for im in json.load(open(tr_ann, encoding="utf-8"))["images"] if (im["width"], im["height"]) != (800, 800)]
    return os.path.join(img_dir, gt["images"][0]["file_name"]), os.path.join(tr_dir, odd[0]["file_name"])


def test_dome_backbone_matches_full_forward():
    """加载的 EMA 骨干：eval 模式、无梯度；对一张 holdout 图像的输出与 Dome 完整前向中 self.backbone 的输出逐元素相同；
    load_image_dome 与 Dome 评测预处理（Resize 800 + ConvertPILImage）相同，含一张非 800×800 的 train_sub 图像；
    800×800 图像上 load_image（原图）与 load_image_dome 相同。"""
    paths = _dome_inputs()
    if paths is None:
        print("SKIP test_dome_backbone_matches_full_forward：缺少检查点或数据")
        return
    path, odd = paths
    from experiments.h12 import dome_backbone as DB
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DB.build_model(CKPT).to(dev)
    bb = DB.load_backbone(CKPT, dev)
    assert not bb.training and not any(p.requires_grad for p in bb.parameters())
    assert all(not m.training for m in bb.modules())
    from PIL import Image
    from src.data.transforms import Compose  # Dome-DETR 的 Compose（dome_backbone 已把仓库加入 sys.path）
    tf = Compose(ops=[dict(type="Resize", size=[800, 800]), dict(type="ConvertPILImage", dtype="float32", scale=True)])
    for p in (path, odd):
        with Image.open(p) as im:
            ref = tf(im.convert("RGB"))
            size = im.size
        u8, wh = DB.load_image_dome(p)
        assert wh == size and torch.equal(torch.as_tensor(ref).float(), DB.to_float(u8)), f"{p}: 预处理与 Dome 评测预处理不同"
    assert size != (800, 800)
    assert torch.equal(DB.load_image(path), DB.load_image_dome(path)[0])
    x = DB.to_float(DB.load_image_dome(path)[0])[None].to(dev)
    seen = {}
    h = model.backbone.register_forward_hook(lambda m, i, o: seen.setdefault("out", [t.detach().clone() for t in o]))
    with torch.no_grad():
        model(x)
        mine = bb(x)
    h.remove()
    assert [t.shape[1] for t in mine] == list(BACKBONE_CHANNELS)
    assert [800 // t.shape[-1] for t in mine] == list(BACKBONE_STRIDES)
    assert not any(t.requires_grad for t in mine)
    for a, b in zip(seen["out"], mine):
        assert torch.equal(a, b), float((a - b).abs().max())


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        try:
            f()
            print("PASS", f.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {f.__name__}: {e!r}")
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    sys.exit(1 if failed else 0)
