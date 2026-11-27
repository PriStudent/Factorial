"""H14 method: a lattice loss on Dome-DETR's edge distributions - put the probability mass of each edge of a small matched
prediction into the label's integer pixel cell [g - 0.5, g + 0.5).

Why: AI-TOD-v2 labels are integer pixel coordinates; choosing the right integer per edge doubles holdout AP_vt (gt-oracle,
P2-H14-DEC-ORACLE-*), but the trained distributions are diffuse (mean largest-cell mass 0.325) and their argmax cell is no
better than rounding the mean (P2-H14-20261127-105202-s0). Dome's own FGL loss targets the continuous edge; this term targets
the cell directly. Decoding uses the exported cell probabilities (lattice_export + experiments/quant/lattice_decode.py).

Loss (final decoder layer only, Hungarian indices of the final layer, recomputed with the criterion's own matcher):
  for matched gt with sqrt(w*h) < lattice_max_side (original pixels, via target["orig_size"], manifest dome.data.orig_size):
    p_n = softmax(pred_corners) per edge; pos_n = bin positions (lattice_export.edge_positions; reference points detached,
    as Dome's loss_local does), scaled by orig_size; g = round(gt edge in pixels) (labels are integers up to float noise);
    L = mean over edges whose cell contains at least one bin of  -log(sum_{pos_n in cell} p_n + 1e-6)
  loss_lattice = lattice_weight * L (added to the loss dict; 0 / absent when lattice_weight = 0).
Edges whose cell contains no bin (gt far from the reference box) are skipped and counted.

Registration: DomeCriterion is re-registered under its own name (force=True, as export_eval / lattice_export do); the
subclass repeats the parent's __init__ signature (Dome builds the config schema from it: dome.core.extract_schema) and adds
lattice_weight (default 0 = identical to the original criterion) and lattice_max_side (default 16).
Manifest ids: dome.criterion.class, dome.criterion.init, dome.criterion.forward, dome.criterion.matcher_call,
dome.criterion.src_perm, dome.core.extract_schema, dome.decoder.train_corners, dome.decoder.train_up, dome.data.orig_size,
dome.utils.weighting_function, dome.utils.distance2bbox.
Status: unit tests run (tests/test_lattice_export.py); GPU training see the H14 design document.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.core import register
from src.zoo.dome.box_ops import box_cxcywh_to_xyxy
from src.zoo.dome.dome_criterion import DomeCriterion as _CritBase
from src.zoo.dome.dome_utils import weighting_function

from .lattice_export import edge_positions

STATS = {"n_edges": 0, "n_edges_no_bin": 0, "n_calls": 0}


def lattice_nll(prob, pos_px, g_px, eps=1e-6):
    """prob, pos_px (M, 4, R+1); g_px (M, 4) integer-valued -> (sum of -log cell mass over valid edges, n valid, n no-bin)"""
    g = torch.round(g_px)[..., None]
    in_cell = (pos_px >= g - 0.5) & (pos_px < g + 0.5)
    valid = in_cell.any(-1)
    mass = (prob * in_cell).sum(-1)
    nll = -torch.log(mass + eps)
    return nll[valid].sum(), int(valid.sum()), int((~valid).sum())


class LatticeDomeCriterion(_CritBase):
    def __init__(
        self,
        matcher,
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,
        num_classes=80,
        reg_max=32,
        boxes_weight_format=None,
        share_matched_indices=False,
        defe_density_map_weight=4,
        density_recall_penalty=0.3,
        mal_alpha=None,
        use_uni_set=True,
        lattice_weight=0.0,
        lattice_max_side=16.0,
    ):
        super().__init__(matcher, weight_dict, losses, alpha=alpha, gamma=gamma, num_classes=num_classes, reg_max=reg_max,
                         boxes_weight_format=boxes_weight_format, share_matched_indices=share_matched_indices,
                         defe_density_map_weight=defe_density_map_weight, density_recall_penalty=density_recall_penalty,
                         mal_alpha=mal_alpha, use_uni_set=use_uni_set)
        self.lattice_weight = float(lattice_weight)
        self.lattice_max_side = float(lattice_max_side)

    def loss_lattice(self, outputs, targets, indices):
        idx = self._get_src_permutation_idx(indices)
        dev = outputs["pred_corners"].device
        if idx[0].numel() == 0:
            return torch.zeros((), device=dev)
        tgt = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, indices)], dim=0).float()
        size = torch.cat([t["orig_size"][None].expand(len(j), 2) for t, (_, j) in zip(targets, indices)], dim=0).float().to(dev)
        s4 = size.repeat(1, 2)                                            # (M, 4): w, h, w, h
        g = box_cxcywh_to_xyxy(tgt) * s4
        side = ((g[:, 2] - g[:, 0]).clamp(min=0) * (g[:, 3] - g[:, 1]).clamp(min=0)).sqrt()
        keep = side < self.lattice_max_side
        if not keep.any():
            return torch.zeros((), device=dev)
        R = self.reg_max
        corners = outputs["pred_corners"][idx][keep].float().reshape(-1, 4, R + 1)
        refs = outputs["ref_points"][idx][keep].detach().float()
        project = weighting_function(R, outputs["up"], outputs["reg_scale"]).float()
        pos = edge_positions(refs, project, outputs["reg_scale"].float()) * s4[keep][..., None]
        tot, n, n_nobin = lattice_nll(F.softmax(corners, -1), pos, g[keep])
        STATS["n_edges"] += n
        STATS["n_edges_no_bin"] += n_nobin
        STATS["n_calls"] += 1
        return tot / max(n, 1)

    def forward(self, outputs, targets, **kwargs):
        losses = super().forward(outputs, targets, **kwargs)
        if self.lattice_weight > 0 and "pred_corners" in outputs:
            outputs_without_aux = {k: v for k, v in outputs.items() if "aux" not in k}
            indices = self.matcher(outputs_without_aux, targets)["indices"]
            losses["loss_lattice"] = torch.nan_to_num(self.loss_lattice(outputs, targets, indices) * self.lattice_weight, nan=0.0)
        return losses


# create() takes the class by type name from the registering module (F22)
DomeCriterion = LatticeDomeCriterion
register(name="DomeCriterion", force=True)(LatticeDomeCriterion)
