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


def test_lattice_nll_and_gradient():
    from geophys.adapters.dome_detr.lattice_loss import lattice_nll
    pos = torch.tensor([[[9.6, 10.1, 10.4, 10.7, 11.2]] * 4])        # cells: 10, 10, 10, 11, 11
    logits = torch.zeros(1, 4, 5, requires_grad=True)
    g = torch.tensor([[11.0, 10.0, 10.0, 30.0]])                      # last edge: no bin in its cell
    tot, n, nob = lattice_nll(torch.softmax(logits, -1), pos, g - 1e-9)
    assert n == 3 and nob == 1
    expect = -torch.log(torch.tensor(0.4 + 1e-6)) - 2 * torch.log(torch.tensor(0.6 + 1e-6))   # cell 11: 10.7, 11.2; cell 10: 9.6, 10.1, 10.4
    assert torch.allclose(tot, expect, atol=1e-5)
    tot.backward()
    assert logits.grad[0, 0, 3] < 0 and logits.grad[0, 0, 0] > 0      # pushes mass into the label cell (11)


def test_criterion_registered_and_configurable():
    from src.core import YAMLConfig
    from geophys.adapters.dome_detr.lattice_loss import LatticeDomeCriterion
    cfg_path = os.path.join(ROOT, "third_party", "Dome-DETR", "configs", "dome", "Dome-S-AITOD.yml")
    c0 = YAMLConfig(cfg_path).criterion
    assert isinstance(c0, LatticeDomeCriterion) and c0.lattice_weight == 0.0
    c1 = YAMLConfig(cfg_path, DomeCriterion={"lattice_weight": 1.5, "lattice_max_side": 12}).criterion
    assert c1.lattice_weight == 1.5 and c1.lattice_max_side == 12.0
    assert c1.weight_dict == c0.weight_dict and c1.losses == c0.losses and c1.reg_max == c0.reg_max


def test_loss_lattice_on_matched_small_targets():
    from geophys.adapters.dome_detr.lattice_loss import LatticeDomeCriterion
    R = 32
    crit = LatticeDomeCriterion(matcher=None, weight_dict={}, losses=[], reg_max=R, lattice_weight=1.0)
    torch.manual_seed(3)
    Q = 4
    refs = torch.tensor([[[0.5, 0.5, 8 / 800, 8 / 800]] * Q])          # 8 px reference boxes at the image centre
    out = dict(pred_corners=torch.randn(1, Q, 4 * (R + 1), requires_grad=True), ref_points=refs,
               up=torch.tensor([0.5]), reg_scale=torch.tensor([4.0]))
    tgt = [dict(boxes=torch.tensor([[0.5, 0.5, 7 / 800, 9 / 800], [0.2, 0.2, 40 / 800, 40 / 800]]),
                orig_size=torch.tensor([800, 800]))]
    idx = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    l = crit.loss_lattice(out, tgt, idx)                               # only the 7x9 px target counts (40 px > 16)
    assert l.item() > 0
    l.backward()
    g = out["pred_corners"].grad.reshape(1, Q, 4, R + 1)
    assert g[0, 0].abs().sum() > 0 and g[0, 1].abs().sum() == 0 and g[0, 2:].abs().sum() == 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
