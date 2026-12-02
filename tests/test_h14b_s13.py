"""H14-B section 13: comb arm (head + feat concat) + early stopping (_should_stop, val_loss, best-epoch weights)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.h12.data import MODE
from experiments.h12.model import ARMS, BACKBONE_CHANNELS, BACKBONE_STRIDES, FEAT_REDUCED, Refiner, n_params
from experiments.quant.h14b_train import _should_stop, apply_gpu_mem_fraction


def test_arms_contains_comb_and_mode_is_dome():
    assert "comb" in ARMS and MODE["comb"] == "dome"


def test_comb_params_equals_head_plus_feat_reduce_layers():
    head = Refiner("head", 2.0, 8)
    feat = Refiner("feat", 2.0, 8)
    comb = Refiner("comb", 2.0, 8)
    reduce_params = sum(p.numel() for r in feat.reduce for p in r.parameters() if p.requires_grad)
    extra_first_conv = (3 + FEAT_REDUCED * len(BACKBONE_CHANNELS) - 3) * 32 * 3 * 3  # first 3x3 conv 32 out, bias=False
    assert n_params(comb) == n_params(head) + reduce_params + extra_first_conv


def test_comb_windows_match_head_and_feat_concat_on_800x800():
    torch.manual_seed(0)
    comb = Refiner("comb", 2.0, 8)
    head = Refiner("head", 2.0, 8)
    feat = Refiner("feat", 2.0, 8)
    # share reduce weights so comb's feat part matches feat's
    for cr, fr in zip(comb.reduce, feat.reduce):
        cr.load_state_dict(fr.state_dict())
    image = torch.rand(3, 800, 800)                       # [0, 1] floats, like Prep after to_float
    feats = [torch.rand(C, 800 // s, 800 // s) for C, s in zip(BACKBONE_CHANNELS, BACKBONE_STRIDES)]
    reduced = feat.reduce_feats(feats)
    xywh = np.array([[100.3, 200.1, 7.0, 6.0], [50.0, 50.0, 10.0, 10.0]], np.float64)
    w_comb = comb.windows(xywh, image=image, reduced=reduced, scale=(1.0, 1.0))
    w_head = head.windows(xywh, image=image)
    w_feat = feat.windows(xywh, reduced=reduced, scale=(1.0, 1.0))
    assert w_comb.shape == (2, 3 + FEAT_REDUCED * len(BACKBONE_CHANNELS), 64, 64)
    torch.testing.assert_close(w_comb[:, :3], w_head)
    torch.testing.assert_close(w_comb[:, 3:], w_feat)


def test_comb_windows_use_scaled_coords_for_both_parts():
    # section 13.5: non-800 originals -> Dome-resized tensor, both window parts sampled at coordinates * scale
    from experiments.h12.model import grid_tensors, sample_windows
    torch.manual_seed(1)
    comb = Refiner("comb", 2.0, 8)
    image = torch.rand(3, 800, 800)
    reduced = [torch.rand(FEAT_REDUCED, 800 // s, 800 // s) for s in BACKBONE_STRIDES]
    xywh = np.array([[100.0, 200.0, 7.0, 6.0]], np.float64)
    sc = (800 / 799.0, 800 / 801.0)
    w = comb.windows(xywh, image=image, reduced=reduced, scale=sc)
    xs, ys = grid_tensors(xywh, 2.0, image.device)
    torch.testing.assert_close(w[:, :3], sample_windows(image, xs * sc[0], ys * sc[1], 1))
    w1 = comb.windows(xywh, image=image, reduced=reduced, scale=(1.0, 1.0))
    assert not torch.allclose(w, w1)                       # scale really changes the sampled region


def test_comb_split_conv_equals_concatenated_conv():
    # section 13.6: forward on (w_head, w_feat) must equal forward on cat([w_head, w_feat]) (same parameters)
    torch.manual_seed(2)
    comb = Refiner("comb", 2.0, 8).eval()
    for p in comb.net.mlp[-1].parameters():                  # zero-init head would hide differences: randomise it
        torch.nn.init.normal_(p, std=0.5)
    image = torch.rand(3, 800, 800)
    reduced = [torch.rand(FEAT_REDUCED, 800 // s, 800 // s) for s in BACKBONE_STRIDES]
    xywh = np.array([[100.3, 200.1, 7.0, 6.0], [50.0, 60.0, 10.0, 9.0], [300.0, 310.0, 5.0, 5.0]], np.float64)
    cat = comb.windows(xywh, image=image, reduced=reduced, scale=(1.0, 1.0))
    parts = comb.windows(xywh, image=image, reduced=reduced, scale=(1.0, 1.0), parts=True)
    assert isinstance(parts, tuple) and parts[0].shape[1] == 3 and parts[1].shape[1] == 256
    scal = torch.rand(3, 3)
    cls = torch.tensor([0, 3, 7])
    with torch.no_grad():
        a = comb(cat, scal, cls)
        b = comb(parts, scal, cls)
    assert a.abs().max() > 1e-3
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    # gradients agree too
    comb.train()
    for p in comb.parameters():
        p.grad = None
    comb(cat, scal, cls).sum().backward()
    g_cat = comb.net.conv[0].weight.grad.clone()
    for p in comb.parameters():
        p.grad = None
    comb(parts, scal, cls).sum().backward()
    torch.testing.assert_close(comb.net.conv[0].weight.grad, g_cat, rtol=1e-3, atol=1e-4)


def test_should_stop_patience_2_basic_cases():
    assert _should_stop([0.5], 2) is False                            # not enough history
    assert _should_stop([0.5, 0.4], 2) is False                       # exactly 2 epochs
    assert _should_stop([0.5, 0.4, 0.3], 2) is False                  # monotone down
    # prereg example: val_ce=[0.5,0.4,0.3,0.35,0.4] -> at epoch 4 (idx 4): running_min(before last 2)=min([0.5,0.4,0.3])=0.3;
    # epoch 3=0.35>0.3, epoch 4=0.4>0.3 -> stop
    assert _should_stop([0.5, 0.4, 0.3, 0.35, 0.4], 2) is True
    assert _should_stop([0.5, 0.4, 0.3, 0.35], 2) is False            # only one epoch worse
    assert _should_stop([0.5, 0.4, 0.3, 0.35, 0.4, 0.28], 2) is False  # saw a new min: not stopped yet


def test_should_stop_ties_do_not_trigger():
    # a non-strict regression (equal to running min) should not count as "worse"
    assert _should_stop([0.5, 0.3, 0.3, 0.3], 2) is False


def test_gpu_mem_fraction_cpu_noop_and_bounds():
    assert apply_gpu_mem_fraction(None, torch.device("cuda")) is False
    assert apply_gpu_mem_fraction(0.5, torch.device("cpu")) is False          # no CUDA call on CPU
    for bad in (0.0, -0.1, 1.5):
        try:
            apply_gpu_mem_fraction(bad, torch.device("cuda"))
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
