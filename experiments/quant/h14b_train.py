"""H14-B classifier trainer (docs/phases/P2_H14B_resolution_signal.md section 2).

Trains the per-edge floor/ceil/keep classifier on either synthetic (B1, B2) or real AI-TOD-v2 (B3), with the |p-g|<1 filter on the target (out-of-range edges set to ignore_index=-100 and excluded from loss AND from reported accuracy). Reuses experiments.quant.lattice internals (Refiner, scalars, group_by_image, loader) and only overrides the data source and the target masking. arm=head uses raw pixels, arm=box uses no-image control, arm=feat uses a frozen backbone's stride-4 features (the finest level in experiments.h12.model.BACKBONE_STRIDES).

  python -m experiments.quant.h14b_train --arm head --dataset-kind synthetic \\
      --img-dir <dir> --ann-json <dir>/annotations.json --samples <dir>/samples.npz \\
      --val-samples <dir>/samples.npz --val-ann-json <dir>/annotations.json --val-img-dir <dir> \\
      --epochs 8 --lr 1e-3 --c 2 --seed 0 --out {out}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from experiments.h12 import data as D  # noqa: E402
from experiments.h12 import geometry as G  # noqa: E402
from experiments.h12.model import HIDDEN, Refiner, n_params  # noqa: E402
from experiments.h12.refine import WEIGHT_DECAY, Prep, _autocast  # noqa: E402
from experiments.quant.h14b_step0 import lattice_targets_mask  # noqa: E402
from experiments.quant.h14c_provenance import edge_keep_mask  # noqa: E402


IGNORE_IDX = -100


def sha256(path):
    if path is None or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_gpu_mem_fraction(fraction, device):
    """Section 13.4: limit this process's CUDA caching allocator. No-op for None or non-CUDA devices; rejects values outside (0, 1]."""
    if fraction is None or device.type != "cuda":
        return False
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"--gpu-mem-fraction must be in (0, 1], got {fraction}")
    idx = device.index if device.index is not None else torch.cuda.current_device()   # torch.device('cuda') has no index
    torch.cuda.set_per_process_memory_fraction(float(fraction), idx)
    return True


def masked_targets(samples):
    """(N, 4) int64 targets in {0, 1, 2}, with out-of-range edges set to IGNORE_IDX.
    If samples carries "shift_sign" (addendum section 11, label-free sanity check), the target is instead the direction of
    the known injected centre shift: x edges -> dx > 0, y edges -> dy > 0; every edge counts."""
    if samples.get("shift_sign") is not None:
        d = samples["shift_sign"]
        t = np.stack([d[:, 0] > 0, d[:, 1] > 0, d[:, 0] > 0, d[:, 1] > 0], 1).astype(np.int64)
        return t, np.ones_like(t, dtype=bool)
    cls, inr = lattice_targets_mask(samples["pbox"], samples["gbox"])
    if samples.get("edge_keep") is not None:      # addendum section 12: restrict to an edge subset (h14c_provenance)
        inr = inr & samples["edge_keep"]
    t = cls.astype(np.int64, copy=True)
    t[~inr] = IGNORE_IDX
    return t, inr


def perturb_center(samples, sigma, seed, shift_sign=False):
    """H14-B addendum section 10 (real-image positive control): shift every predicted box by a known random centre offset
    (dx, dy) ~ N(0, sigma) px, size unchanged, so the no-image arm cannot see the shift. Returns a new samples dict."""
    if sigma <= 0:
        return samples
    rng = np.random.default_rng(seed)
    p = samples["pbox"].copy()
    d = rng.normal(0.0, sigma, (len(p), 2))
    p[:, :2] += d
    out = dict(samples, pbox=p)
    if shift_sign:
        out["shift_sign"] = d
    return out


def make_model(arm, c, n_cls):
    m = Refiner(arm, c, n_cls)
    m.net.mlp[-1] = nn.Linear(HIDDEN, 12)
    nn.init.zeros_(m.net.mlp[-1].weight)
    nn.init.zeros_(m.net.mlp[-1].bias)
    return m


def load_backbone(ckpt_path, device):
    """Frozen Dome backbone that outputs 4 feature maps; stride-4 is index 0."""
    from experiments.h12 import dome_backbone as DB
    return DB.load_backbone(ckpt_path, device)


def _batches_over(samples, paths, model, device, batch_images, rng, amp, workers, train, backbone=None):
    """Mirrors experiments.quant.lattice._batches_over, with optional backbone forward for arm=feat."""
    ids, offs = D.group_by_image(samples["image_id"])
    order = D.epoch_batches(len(ids), batch_images, rng) if train else \
        [list(range(i, min(i + batch_images, len(ids)))) for i in range(0, len(ids), batch_images)]
    scal = torch.as_tensor(G.scalars(samples["pbox"], samples["score"]))
    cls = torch.as_tensor(samples["category_id"], dtype=torch.long).clamp(min=0, max=model.n_cls - 1)
    for idx, imgs in D.loader(paths, order, D.MODE[model.arm], workers):
        sel = np.concatenate([np.arange(*offs[i]) for i in idx])
        with _autocast(device, amp):
            prep = Prep(model, imgs, backbone, device, [0.0])
            wl = [prep.windows(b, samples["pbox"][offs[i][0]:offs[i][1]]) for b, i in enumerate(idx)]
            if wl and isinstance(wl[0], tuple):       # comb (section 13.6): concatenate each channel group over the batch separately
                win = tuple(torch.cat([w[k] for w in wl]) for k in range(len(wl[0])))
            else:
                win = torch.cat(wl)
            out = model(win, scal[sel].to(device), cls[sel].to(device))
        yield sel, out.float().reshape(-1, 4, 3)


@torch.no_grad()
def val_loss(model, samples, paths, *, device, batch_images, amp, workers, backbone):
    """Section 13.2: CE on in-range edges, same ignore_index as training; no bootstrapping, mean over edges."""
    model.to(device).eval()
    tgt_np, _ = masked_targets(samples)
    tgt = torch.as_tensor(tgt_np)
    tot, n = 0.0, 0
    for sel, logits in _batches_over(samples, paths, model, device, batch_images, None, amp, workers, False, backbone=backbone):
        t = tgt[sel].to(device).reshape(-1)
        loss = F.cross_entropy(logits.reshape(-1, 3), t, ignore_index=IGNORE_IDX, reduction="sum")
        in_range = (t != IGNORE_IDX).sum().item()
        tot += float(loss.detach())
        n += int(in_range)
    model.train()
    return tot / max(n, 1)


def _should_stop(val_hist, patience):
    """Section 13.2: stop when the last `patience` epochs are all worse than the running min (not counting them).
    With patience=2 and val_hist=[0.5,0.4,0.3,0.35,0.4]: min(before ep 3)=0.3, ep 3=0.35>0.3 and ep 4=0.4>0.3 -> True."""
    if len(val_hist) < patience + 1:
        return False
    cut = len(val_hist) - patience
    best_before = min(val_hist[:cut])
    return all(val_hist[cut + k] > best_before for k in range(patience))


def train_epochs(model, samples, paths, *, lr, epochs, batch_images, seed, device, workers, amp, backbone, log,
                 val_samples=None, val_paths=None, early_stop=False, patience=2):
    """H14-B trainer. Section 13.2: with early_stop=True, run val after each epoch; if val CE did not drop for `patience` epochs, stop; keep best-epoch weights."""
    tgt_np, _ = masked_targets(samples)
    tgt = torch.as_tensor(tgt_np)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    n_img = len(D.group_by_image(samples["image_id"])[0])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, math.ceil(n_img / batch_images)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    rng = np.random.default_rng(seed)
    hist, val_hist, t0 = [], [], time.perf_counter()
    best_ce, best_ep, best_state = float("inf"), -1, None
    stopped_at = None
    for ep in range(epochs):
        tot, n = 0.0, 0
        for sel, logits in _batches_over(samples, paths, model, device, batch_images, rng, amp, workers, True, backbone=backbone):
            t = tgt[sel].to(device).reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, 3), t, ignore_index=IGNORE_IDX)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()) * len(sel)
            n += len(sel)
        hist.append(tot / max(n, 1))
        if early_stop:
            vce = val_loss(model, val_samples, val_paths, device=device, batch_images=batch_images, amp=amp,
                           workers=workers, backbone=backbone)
            val_hist.append(vce)
            if vce < best_ce - 1e-12:                        # strict improvement; ties keep earlier epoch
                best_ce, best_ep = vce, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            log(f"epoch {ep}: ce {hist[-1]:.5f} val_ce {vce:.5f} (best ep {best_ep} val_ce {best_ce:.5f}, {time.perf_counter() - t0:.0f} s)")
            if _should_stop(val_hist, patience):
                stopped_at = ep
                log(f"early-stop at epoch {ep} (patience {patience}); restoring best epoch {best_ep} weights")
                break
        else:
            log(f"epoch {ep}: ce {hist[-1]:.5f} ({time.perf_counter() - t0:.0f} s)")
    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    return dict(ce_per_epoch=hist, val_ce_per_epoch=val_hist, best_epoch=int(best_ep) if best_ep >= 0 else None,
                stopped_at_epoch=stopped_at, early_stop=bool(early_stop), patience=int(patience),
                t_train_s=time.perf_counter() - t0)


@torch.no_grad()
def predict(model, samples, paths, *, device, batch_images, amp, workers, backbone):
    model.to(device).eval()
    k = np.zeros((len(samples["image_id"]), 4), np.int64)
    for sel, logits in _batches_over(samples, paths, model, device, batch_images, None, amp, workers, False, backbone=backbone):
        k[sel] = logits.argmax(-1).cpu().numpy()
    return k


def acc_in_range(k_pred, samples):
    """Accuracy on in-range edges only. Also per-edge."""
    t, inr = masked_targets(samples)
    hit = (k_pred == t) & inr & (t != IGNORE_IDX)
    per = []
    for e in range(4):
        n = int(inr[:, e].sum())
        c = int(hit[:, e].sum())
        per.append(dict(n=n, acc=float(c / n) if n else 0.0))
    nt = int(inr.sum())
    ct = int(hit.sum())
    return dict(all=float(ct / nt) if nt else 0.0, per_edge=per, n_total=nt, n_correct=ct)


def paired_delta_ci(k_a, k_b, samples, n_boot=500, seed=0):
    """Paired bootstrap on per-sample accuracies (image-grouped): delta (arm A - arm B) + 95% CI, on in-range edges."""
    t, inr = masked_targets(samples)
    hit_a = ((k_a == t) & inr).astype(np.int64)
    hit_b = ((k_b == t) & inr).astype(np.int64)
    inr_i = inr.astype(np.int64)
    img = samples["image_id"]
    _, offs = D.group_by_image(img)
    per_img = np.empty(len(offs), np.float64)
    for i, (a, z) in enumerate(offs):
        n = inr_i[a:z].sum()
        if n == 0:
            per_img[i] = np.nan
            continue
        per_img[i] = (hit_a[a:z].sum() - hit_b[a:z].sum()) / n
    valid = ~np.isnan(per_img)
    pv = per_img[valid]
    rng = np.random.default_rng(seed)
    bo = rng.integers(0, len(pv), size=(n_boot, len(pv)))
    stats = pv[bo].mean(axis=1)
    return dict(delta=float(pv.mean()), ci95=[float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))],
                ci_excludes_0=bool((np.percentile(stats, 2.5) > 0) or (np.percentile(stats, 97.5) < 0)),
                n_images=int(valid.sum()), n_boot=int(n_boot))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("head", "box", "feat", "comb"))
    ap.add_argument("--dataset-kind", required=True, choices=("synthetic", "real"))
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--ann-json", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--val-img-dir", required=True)
    ap.add_argument("--val-ann-json", required=True)
    ap.add_argument("--val-samples", required=True)
    ap.add_argument("--backbone-ckpt", default=None, help="feat and comb arms (frozen Dome backbone; H14-B section 13.1)")
    ap.add_argument("--n-cls", type=int, default=8, help="number of classes used by the class embedding (real: 8 for AI-TOD-v2, synthetic: 1)")
    ap.add_argument("--c", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-images", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--perturb-center", type=float, default=0.0,
                    help="addendum section 10: N(0, sigma) px centre shift of every predicted box (train and val); 0 = off")
    ap.add_argument("--perturb-seed", type=int, default=100, help="train uses this seed, val uses this seed + 1")
    ap.add_argument("--target", default="lattice", choices=("lattice", "shift-sign"),
                    help="shift-sign (addendum section 11): predict the direction of the injected centre shift; needs --perturb-center > 0")
    ap.add_argument("--edge-subset", default="all", choices=("all", "clean", "touched", "nonlattice", "lattice"),
                    help="addendum section 12: lattice target only on this edge subset, train and val (h14c_provenance)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=None,
                    help="section 13.4: cap this process's CUDA allocator at this fraction of GPU memory (frees cache instead of growing; OOM instead of "
                         "starving the Windows desktop). Does not change the maths. None = no cap")
    ap.add_argument("--early-stop", action="store_true",
                    help="section 13.2: validate per epoch (CE on val), stop if val CE has not decreased for 2 consecutive epochs, predict with best-epoch weights")
    ap.add_argument("--early-stop-patience", type=int, default=2,
                    help="section 13.2 fixed rule: stop when current and previous epoch both > running min (default 2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = os.path.dirname(os.path.abspath(a.out))
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(a.seed)
    apply_gpu_mem_fraction(a.gpu_mem_fraction, device)

    ss = a.target == "shift-sign"
    if ss and a.perturb_center <= 0:
        sys.exit("--target shift-sign needs --perturb-center > 0")
    train_s = perturb_center(D.load_samples(a.samples), a.perturb_center, a.perturb_seed, ss)
    val_s = perturb_center(D.load_samples(a.val_samples), a.perturb_center, a.perturb_seed + 1, ss)
    train_ann = json.load(open(a.ann_json, encoding="utf-8"))
    val_ann = json.load(open(a.val_ann_json, encoding="utf-8"))
    train_fn = D.file_names(train_ann)
    val_fn = D.file_names(val_ann)
    if a.edge_subset != "all":
        if ss:
            sys.exit("--edge-subset applies to the lattice target only")
        train_s = dict(train_s, edge_keep=edge_keep_mask(train_s["image_id"], train_fn, a.edge_subset))
        val_s = dict(val_s, edge_keep=edge_keep_mask(val_s["image_id"], val_fn, a.edge_subset))
    train_ids, _ = D.group_by_image(train_s["image_id"])
    val_ids, _ = D.group_by_image(val_s["image_id"])
    train_paths = [os.path.join(a.img_dir, train_fn[int(i)]) for i in train_ids]
    val_paths = [os.path.join(a.val_img_dir, val_fn[int(i)]) for i in val_ids]

    model = make_model(a.arm, a.c, a.n_cls)
    backbone = None
    if a.arm in ("feat", "comb"):
        if not a.backbone_ckpt:
            sys.exit(f"{a.arm} arm needs --backbone-ckpt")
        backbone = load_backbone(a.backbone_ckpt, device)
    amp = not a.no_amp

    res = dict(
        arm=a.arm, dataset_kind=a.dataset_kind, c=a.c, lr=a.lr, epochs=a.epochs, seed=a.seed,
        n_cls=a.n_cls, n_params_trainable=n_params(model),
        perturb_center=a.perturb_center, perturb_seed=a.perturb_seed, target=a.target, edge_subset=a.edge_subset,
        early_stop=bool(a.early_stop), early_stop_patience=int(a.early_stop_patience), gpu_mem_fraction=a.gpu_mem_fraction,
        samples=a.samples, samples_sha256=sha256(a.samples),
        val_samples=a.val_samples, val_samples_sha256=sha256(a.val_samples),
        ann_json=a.ann_json, val_ann_json=a.val_ann_json,
        img_dir=a.img_dir, val_img_dir=a.val_img_dir,
        n_train=int(len(train_s["image_id"])), n_val=int(len(val_s["image_id"])),
        n_train_inrange_edges=int(masked_targets(train_s)[1].sum()),
        n_val_inrange_edges=int(masked_targets(val_s)[1].sum()),
    )
    log = lambda m: print(m, flush=True)   # noqa: E731
    res.update(train_epochs(model, train_s, train_paths, lr=a.lr, epochs=a.epochs, batch_images=a.batch_images,
                            seed=a.seed, device=device, workers=a.workers, amp=amp, backbone=backbone, log=log,
                            val_samples=val_s, val_paths=val_paths, early_stop=a.early_stop, patience=a.early_stop_patience))

    k_val = predict(model, val_s, val_paths, device=device, batch_images=a.batch_images, amp=amp, workers=a.workers, backbone=backbone)
    res["accuracy_val"] = acc_in_range(k_val, val_s)
    res["pred_classes_val_sha256"] = hashlib.sha256(k_val.tobytes()).hexdigest()
    np.save(os.path.join(out_dir, "pred_classes_val.npy"), k_val)
    log("val: " + json.dumps(res["accuracy_val"]))

    wpath = os.path.join(out_dir, "classifier.pt")
    torch.save(dict(state_dict=model.state_dict(), arm=a.arm, c=a.c, n_cls=a.n_cls), wpath)
    res["weights_sha256"] = sha256(wpath)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
