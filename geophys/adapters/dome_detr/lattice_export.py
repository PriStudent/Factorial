"""H14: export, for every small prediction, the probability that each box edge lies in each of four integer pixel cells.

Dome-DETR (from D-FINE) predicts each edge as a distribution over reg_max + 1 bins (pred_corners); the box edge is the
integral sum_n p_n W(n) (manifest dome.decoder.integral, dome.utils.weighting_function) decoded by distance2bbox
(dome.utils.distance2bbox, third_party/Dome-DETR/src/zoo/dome/dome_utils.py:123-146):
    x1 = cx - (0.5 rs + d_x1) w / rs,  y1 = cy - (0.5 rs + d_y1) h / rs,  x2 = cx + (0.5 rs + d_x2) w / rs,  y2 = ...
with (cx, cy, w, h) the layer's reference box (normalised), rs = |reg_scale|. Each bin n therefore places the edge at a
definite position; scaling by the original image size gives pixels. For each edge with mean m we report base = floor(m) - 1
and the probability mass of the bins whose position falls in [k - 0.5, k + 0.5) for k = base .. base + 3 (mass outside
these four cells is not reported; it is 1 - sum).

Manifest ids: dome.decoder.transformer_decoder, dome.decoder.decoder_forward_args, dome.decoder.project_noneval,
dome.decoder.eval_layer_append, dome.decoder.eval_layer_refs, dome.decoder.return_tuple, dome.decoder.eval_outputs,
dome.post.class, dome.post.scale, dome.post.topk, dome.post.query_index, dome.utils.weighting_function, dome.utils.distance2bbox.
Status: unit tests run (tests/test_lattice_export.py); GPU run see docs/phases (H14).

Only active when GEOPHYS_LATTICE_EXPORT=1 (and predictions are exported through export_eval with GEOPHYS_PRED_OUT);
otherwise the post-processor is the original one and nothing is patched. When active:
  - TransformerDecoder.forward (third_party/Dome-DETR/src/zoo/dome/dome_decoder.py:376) is wrapped to keep the eval
    layer's pred_corners and reference points (its return tuple, :476) and its up / reg_scale arguments;
  - DomePostProcessor (src/zoo/dome/postprocessor.py) is re-registered under its own name (force=True, as export_eval
    does for the evaluators) as a subclass whose output dicts carry 'lat_base' (K, 4) and 'lat_mass' (K, 4, 4);
  - the sanity statistic max |integral mean - exported box edge| (pixels) is accumulated in STATS.
The exported boxes, scores and labels are unchanged (the subclass calls the original forward first).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from src.core import register
from src.zoo.dome import dome_decoder as _dec
from src.zoo.dome.dome_utils import weighting_function
from src.zoo.dome.postprocessor import DomePostProcessor as _PostBase

ENV = "GEOPHYS_LATTICE_EXPORT"
N_CELLS = 4
_LAST = {}
STATS = {"max_abs_mean_minus_box_px": 0.0, "n_images": 0}


def edge_positions(ref_cxcywh, project, reg_scale):
    """ref (..., 4) normalised cxcywh, project (R+1,) -> (..., 4, R+1) normalised edge positions of every bin."""
    rs = reg_scale.abs()
    cx, cy, w, h = ref_cxcywh.unbind(-1)
    off = 0.5 * rs + project  # (R+1,)
    x1 = cx[..., None] - off * (w[..., None] / rs)
    y1 = cy[..., None] - off * (h[..., None] / rs)
    x2 = cx[..., None] + off * (w[..., None] / rs)
    y2 = cy[..., None] + off * (h[..., None] / rs)
    return torch.stack([x1, y1, x2, y2], -2)


def cell_masses(prob, pos_px):
    """prob, pos_px (..., 4, R+1) -> mean (..., 4), base (..., 4) long, mass (..., 4, N_CELLS)."""
    mean = (prob * pos_px).sum(-1)
    base = torch.floor(mean).long() - 1
    cell = torch.floor(pos_px + 0.5).long() - base[..., None]  # integer cell index of each bin, relative to base
    mass = torch.zeros(prob.shape[:-1] + (N_CELLS,), dtype=prob.dtype, device=prob.device)
    ok = (cell >= 0) & (cell < N_CELLS)
    mass.scatter_add_(-1, cell.clamp(0, N_CELLS - 1), prob * ok)
    return mean, base, mass


def _wrap_decoder():
    if getattr(_dec.TransformerDecoder.forward, "_geophys_wrapped", False):
        return
    orig = _dec.TransformerDecoder.forward

    def forward(self, target, ref_points_unact, memory, spatial_shapes, bbox_head, score_head, query_pos_head,
                pre_bbox_head, integral, up, reg_scale, *args, **kwargs):
        out = orig(self, target, ref_points_unact, memory, spatial_shapes, bbox_head, score_head, query_pos_head,
                   pre_bbox_head, integral, up, reg_scale, *args, **kwargs)
        if not self.training:
            _LAST.update(corners=out[2][-1].detach(), refs=out[3][-1].detach(), up=up.detach(), reg_scale=reg_scale.detach(),
                         reg_max=self.reg_max)
        return out

    forward._geophys_wrapped = True
    _dec.TransformerDecoder.forward = forward


class LatticePostProcessor(_PostBase):
    def forward(self, outputs, orig_target_sizes):
        res = super().forward(outputs, orig_target_sizes)
        if not os.environ.get(ENV) or self.deploy_mode or not _LAST:
            return res
        R = _LAST["reg_max"]
        corners, refs = _LAST["corners"].float(), _LAST["refs"].float()
        B, Q, _ = corners.shape
        prob = F.softmax(corners.reshape(B, Q, 4, R + 1), dim=-1)
        project = weighting_function(R, _LAST["up"], _LAST["reg_scale"]).float()
        size = orig_target_sizes.float().repeat(1, 2)[:, None, :, None]  # (B, 1, 4, 1): w, h, w, h
        pos = edge_positions(refs, project, _LAST["reg_scale"].float()) * size
        mean, base, mass = cell_masses(prob, pos)
        logits = outputs["pred_logits"]
        scores = torch.sigmoid(logits)
        _, index = torch.topk(scores.flatten(1), logits.shape[1], dim=-1)  # same selection as the base forward
        q = index // self.num_classes
        for b, r in enumerate(res):
            qb = q[b]
            r["lat_base"] = base[b, qb]
            r["lat_mass"] = mass[b, qb]
            box = r["boxes"]  # xyxy pixels
            STATS["max_abs_mean_minus_box_px"] = max(STATS["max_abs_mean_minus_box_px"], float((mean[b, qb] - box).abs().max()))
            STATS["n_images"] += 1
            if STATS["n_images"] % 100 == 0:
                print(f"[geophys] lattice_export {STATS}", flush=True)
        _LAST.clear()
        return res


if os.environ.get(ENV):
    _wrap_decoder()
# create() takes the class by type name from the registering module (F22, as in export_eval)
DomePostProcessor = LatticePostProcessor
register(name="DomePostProcessor", force=True)(LatticePostProcessor)
