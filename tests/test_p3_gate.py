"""P3-3：中心热图分支与门统计。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch  # noqa: E402

from experiments.h12 import centre_gate as C  # noqa: E402
from experiments.h12.model import Refiner, soft_argmax_2d  # noqa: E402


def test_soft_argmax_uniform_is_zero_and_peak_is_cell_centre():
    assert torch.allclose(soft_argmax_2d(torch.zeros(2, 32, 32)), torch.zeros(2, 2), atol=1e-6)
    h = torch.zeros(1, 32, 32)
    h[0, 4, 27] = 100.0          # 行 4（y）、列 27（x）
    assert torch.allclose(soft_argmax_2d(h), torch.tensor([[27.5 / 32 - 0.5, 4.5 / 32 - 0.5]]), atol=1e-5)


def test_pos_head_starts_as_identity_and_default_head_unchanged():
    torch.manual_seed(0)
    a = Refiner("head", 2, 8)
    torch.manual_seed(0)
    b = Refiner("head", 2, 8, pos=True)
    assert a.net.heat is None
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa) and any(k.startswith("net.heat") for k in sb)
    x, s, c = torch.rand(3, 3, 64, 64), torch.rand(3, 3), torch.tensor([0, 1, 2])
    assert torch.allclose(b.eval()(x, s, c), torch.zeros(3, 4), atol=1e-6)


def test_heat_branch_can_learn_a_position():
    """亮点在窗口内的随机位置：热图分支能把中心误差降到明显低于“不动”的水平（框坐标里没有该信息）。"""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    def batch(n):
        t = rng.uniform(-0.25, 0.25, (n, 2))
        x = np.zeros((n, 3, 64, 64), np.float32)
        for i, (u, v) in enumerate(t):
            px, py = int((u + 0.5) * 64), int((v + 0.5) * 64)
            x[i, :, py - 2:py + 3, px - 2:px + 3] = 1.0
        return torch.from_numpy(x), torch.from_numpy(t.astype(np.float32))

    m = Refiner("head", 2, 8, pos=True).train()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    s, c = torch.zeros(32, 3), torch.zeros(32, dtype=torch.long)
    for _ in range(150):
        x, t = batch(32)
        loss = torch.nn.functional.smooth_l1_loss(m(x, s, c)[:, :2], t, beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, t = batch(32)
    with torch.no_grad():
        err = (m.eval()(x, s, c)[:, :2] - t).abs().mean()
    assert err < 0.25 * t.abs().mean(), (float(err), float(t.abs().mean()))


def test_cluster_ci_is_pooled_mean_not_mean_of_image_means():
    r = C.cluster_ci([1, 1, 1, 2], [0.0, 0.0, 0.0, 4.0], [1, 2, 3], n_boot=200, seed=0)
    assert r["mean_diff"] == 1.0 and r["n_boxes"] == 4 and r["n_images_with_boxes"] == 2


def _data():
    gt = dict(images=[{"id": i} for i in range(6)],
              annotations=[{"id": i, "image_id": i, "category_id": 0, "bbox": [10.0, 10.0, 8.0, 8.0], "iscrowd": 0} for i in range(6)])
    det = lambda dx: [{"image_id": i, "category_id": 0, "score": 0.9, "bbox": [10.0 + dx, 10.0, 8.0, 8.0]} for i in range(6)]
    return gt, det


def test_gate_pass_and_fail():
    gt, det = _data()
    r = C.run(gt, det(2.0), det(0.5), det(2.0), det(1.5), n_boot=100)
    assert r["gate_passed"] and r["comparisons"]["head_orig"]["lt16"]["mean_diff"] == -1.5
    r = C.run(gt, det(2.0), det(0.5), det(2.0), det(0.25), n_boot=100)
    assert not r["gate_passed"] and r["judged"] == {"head_orig": True, "head_box": True, "head_ctrl": False}


def test_gate_rejects_misaligned_predictions():
    gt, det = _data()
    try:
        C.run(gt, det(2.0), det(0.5)[::-1], det(2.0), det(1.5), n_boot=10)
    except ValueError:
        return
    raise AssertionError("misaligned predictions accepted")




def test_shift_control_jitter_and_score():
    from experiments.h12 import shift_control as S
    gt = dict(images=[{"id": 0}, {"id": 1}], annotations=[
        {"id": i, "image_id": i % 2, "category_id": 0, "bbox": [50.0 + 20 * i, 60.0, 8.0, 6.0]} for i in range(400)]
        + [{"id": 999, "image_id": 0, "category_id": 0, "bbox": [0.0, 0.0, 40.0, 40.0]}])
    anns, boxes = S.jitter(gt, 0)
    assert len(anns) == 400
    g = np.array([a["bbox"] for a in anns])
    off = boxes[:, :2] + boxes[:, 2:] / 2 - g[:, :2] - g[:, 2:] / 2
    assert abs(off.std() - 1.5) < 0.15 and abs(np.log(boxes[:, 2:] / g[:, 2:]).std() - 0.15) < 0.015
    orig = S.as_dets(anns, boxes)
    perfect = S.as_dets(anns, g)
    assert S.score(gt, orig, perfect, orig, n_boot=50)["can_learn"]
    assert not S.score(gt, orig, orig, orig, n_boot=50)["can_learn"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
