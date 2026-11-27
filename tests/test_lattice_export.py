"""H14 lattice_export: cell masses, agreement of the reconstructed mean with Dome's own decoding, post-processor unchanged."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "Dome-DETR"))

from geophys.adapters.dome_detr import lattice_export as LX  # noqa: E402
from src.zoo.dome.dome_decoder import Integral  # noqa: E402
from src.zoo.dome.dome_utils import distance2bbox, weighting_function  # noqa: E402
from src.zoo.dome.postprocessor import DomePostProcessor as Base  # noqa: E402


def test_cell_masses_simple():
    prob = torch.tensor([[[0.2, 0.3, 0.5]] * 4])            # (1, 4, 3)
    pos = torch.tensor([[[10.2, 10.6, 11.4]] * 4])          # cells 10, 11, 11
    mean, base, mass = LX.cell_masses(prob, pos)
    assert torch.allclose(mean, torch.full((1, 4), 0.2 * 10.2 + 0.3 * 10.6 + 0.5 * 11.4))
    assert base.tolist() == [[9, 9, 9, 9]]                  # floor(10.98) - 1
    assert torch.allclose(mass[0, 0], torch.tensor([0.0, 0.2, 0.8, 0.0]))


def test_mean_matches_dome_decoding():
    torch.manual_seed(0)
    R, B, Q = 32, 2, 5
    up, rs = torch.tensor([0.5]), torch.tensor([4.0])
    project = weighting_function(R, up, rs)
    corners = torch.randn(B, Q, 4 * (R + 1))
    refs = torch.rand(B, Q, 4) * torch.tensor([1.0, 1.0, 0.02, 0.02]) + torch.tensor([0.0, 0.0, 0.005, 0.005])
    dome = distance2bbox(refs, Integral(R)(corners, project), rs)             # cxcywh normalised (Dome's decoding)
    x1y1x2y2 = torch.cat([dome[..., :2] - dome[..., 2:] / 2, dome[..., :2] + dome[..., 2:] / 2], -1)
    prob = torch.softmax(corners.reshape(B, Q, 4, R + 1), -1)
    pos = LX.edge_positions(refs, project, rs)
    mean = (prob * pos).sum(-1)
    assert torch.allclose(mean, x1y1x2y2, atol=1e-6), (mean - x1y1x2y2).abs().max()


def test_postprocessor_unchanged_without_env():
    os.environ.pop(LX.ENV, None)
    torch.manual_seed(1)
    out = dict(pred_logits=torch.randn(2, 7, 3), pred_boxes=torch.rand(2, 7, 4) * 0.5 + 0.25)
    size = torch.tensor([[800.0, 800.0], [640.0, 512.0]])
    a = Base(num_classes=3)(out, size)
    b = LX.LatticePostProcessor(num_classes=3)(out, size)
    for x, y in zip(a, b):
        assert set(y) == {"labels", "boxes", "scores"}
        for k in x:
            assert torch.equal(x[k], y[k])


def test_postprocessor_attaches_cells_with_env():
    torch.manual_seed(2)
    R, B, Q, C = 32, 1, 6, 3
    up, rs = torch.tensor([0.5]), torch.tensor([4.0])
    project = weighting_function(R, up, rs)
    corners = torch.randn(B, Q, 4 * (R + 1))
    refs = torch.rand(B, Q, 4) * torch.tensor([1.0, 1.0, 0.02, 0.02]) + torch.tensor([0.0, 0.0, 0.005, 0.005])
    boxes = distance2bbox(refs, Integral(R)(corners, project), rs)
    out = dict(pred_logits=torch.randn(B, Q, C), pred_boxes=boxes)
    os.environ[LX.ENV] = "1"
    try:
        LX._LAST.update(corners=corners, refs=refs, up=up, reg_scale=rs, reg_max=R)
        LX.STATS["max_abs_mean_minus_box_px"] = 0.0
        r = LX.LatticePostProcessor(num_classes=C)(out, torch.tensor([[800.0, 800.0]]))[0]
    finally:
        os.environ.pop(LX.ENV, None)
    K = Q  # the base post-processor keeps num_top_queries = Q (query, class) pairs
    assert r["lat_base"].shape == (K, 4) and r["lat_mass"].shape == (K, 4, 4)
    assert float(r["lat_mass"].sum(-1).max()) <= 1 + 1e-5
    assert LX.STATS["max_abs_mean_minus_box_px"] < 1e-3


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
