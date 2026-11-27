"""H14 pilot: can the per-edge lattice decision (floor / ceil / keep) be learned from the image around a frozen detector's box?

Reuses the H12 machinery unchanged (samples from experiments.h12.build_samples, windows / backbone / batching from
experiments.h12.refine.Prep and experiments.h12.data, the RefineNet trunk), with a different target and loss:
  target per edge e of (x1, y1, x2, y2): k_e = argmin over {floor(p_e), ceil(p_e), p_e} of |candidate - g_e|
  (g = matched gt edge; ties -> lower index), loss = cross-entropy over the 3 classes, 4 edges averaged.
  The last layer outputs 12 logits, zero-initialised (initial prediction = uniform).
Decoding at inference (only boxes with sqrt(w*h) < 16 px, known classes): each edge takes its argmax class.
arm head = pixel window; box = all-zero window (no image; same scalars, class embedding) - the H12 control.
Also reports, on any samples file given with --acc-samples, edge-class accuracy of the head and of two no-image references:
always-keep and the majority class per edge.

  python -m experiments.quant.lattice --arm head --samples <samples.npz> --c 2 --lr 1e-3 --epochs 8 --seed 0 \\
     --acc-samples <holdout samples.npz> holdout --infer <predictions_holdout.json> holdout holdout --out {out}
"""
from __future__ import annotations

import argparse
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
from eval.evaluate import sha256  # noqa: E402
from experiments.h12 import data as D  # noqa: E402
from experiments.h12 import geometry as G  # noqa: E402
from experiments.h12.model import HIDDEN, Refiner, n_params  # noqa: E402
from experiments.h12.refine import WEIGHT_DECAY, Prep, _autocast, _gt_info  # noqa: E402


def xyxy(b):
    b = np.asarray(b, np.float64).reshape(-1, 4)
    return np.c_[b[:, :2], b[:, :2] + b[:, 2:]]


def lattice_targets(pbox, gbox):
    """xywh (N, 4) each -> (N, 4) int64 in {0 floor, 1 ceil, 2 keep}"""
    p, g = xyxy(pbox), xyxy(gbox)
    cand = np.stack([np.floor(p), np.ceil(p), p], -1)
    return np.abs(cand - g[..., None]).argmin(-1).astype(np.int64)


def apply_classes(pbox, k):
    p = xyxy(pbox)
    cand = np.stack([np.floor(p), np.ceil(p), p], -1)
    q = np.take_along_axis(cand, k[..., None], -1)[..., 0]
    q[:, 2] = np.maximum(q[:, 2], q[:, 0] + 1e-3)
    q[:, 3] = np.maximum(q[:, 3], q[:, 1] + 1e-3)
    return np.c_[q[:, :2], q[:, 2:] - q[:, :2]]


def make_model(arm, c, n_cls):
    m = Refiner(arm, c, n_cls)
    m.net.mlp[-1] = nn.Linear(HIDDEN, 12)
    nn.init.zeros_(m.net.mlp[-1].weight)
    nn.init.zeros_(m.net.mlp[-1].bias)
    return m


def _batches_over(samples, paths, model, device, batch_images, rng, amp, workers, train):
    ids, offs = D.group_by_image(samples["image_id"])
    order = D.epoch_batches(len(ids), batch_images, rng) if train else \
        [list(range(i, min(i + batch_images, len(ids)))) for i in range(0, len(ids), batch_images)]
    scal = torch.as_tensor(G.scalars(samples["pbox"], samples["score"]))
    cls = torch.as_tensor(samples["category_id"], dtype=torch.long)
    for idx, imgs in D.loader(paths, order, D.MODE[model.arm], workers):
        sel = np.concatenate([np.arange(*offs[i]) for i in idx])
        with _autocast(device, amp):
            prep = Prep(model, imgs, None, device, [0.0])
            win = torch.cat([prep.windows(b, samples["pbox"][offs[i][0]:offs[i][1]]) for b, i in enumerate(idx)])
            out = model(win, scal[sel].to(device), cls[sel].to(device))
        yield sel, out.float().reshape(-1, 4, 3)


def train(model, samples, paths, *, lr, epochs, batch_images, seed, device, workers, amp, log):
    tgt = torch.as_tensor(lattice_targets(samples["pbox"], samples["gbox"]))
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    n_img = len(D.group_by_image(samples["image_id"])[0])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(n_img / batch_images))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    rng = np.random.default_rng(seed)
    hist, t0 = [], time.perf_counter()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for sel, logits in _batches_over(samples, paths, model, device, batch_images, rng, amp, workers, True):
            loss = F.cross_entropy(logits.reshape(-1, 3), tgt[sel].reshape(-1).to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()) * len(sel)
            n += len(sel)
        hist.append(tot / max(n, 1))
        log(f"epoch {ep}: ce {hist[-1]:.5f} ({time.perf_counter() - t0:.0f} s)")
    return dict(ce_per_epoch=hist, t_train_s=time.perf_counter() - t0)


@torch.no_grad()
def predict_classes(model, samples, paths, *, device, batch_images, amp, workers):
    model.to(device).eval()
    k = np.zeros((len(samples["image_id"]), 4), np.int64)
    for sel, logits in _batches_over(samples, paths, model, device, batch_images, None, amp, workers, False):
        k[sel] = logits.argmax(-1).cpu().numpy()
    return k


def accuracy_report(k_pred, samples, train_samples):
    t = lattice_targets(samples["pbox"], samples["gbox"])
    maj = np.array([np.bincount(c, minlength=3).argmax() for c in lattice_targets(train_samples["pbox"], train_samples["gbox"]).T])
    return dict(n=int(len(t)), acc_head=float((k_pred == t).mean()), acc_always_keep=float((t == 2).mean()),
                acc_majority_per_edge=float((t == maj[None, :]).mean()), majority_per_edge=maj.tolist(),
                target_freq=[float((t == c).mean()) for c in range(3)])


@torch.no_grad()
def refine_file(model, dets, file_of_id, img_dir, *, device, batch_images, amp, workers):
    boxes = np.array([d["bbox"] for d in dets], np.float64).reshape(-1, 4)
    cat = np.array([d["category_id"] for d in dets], np.int64)
    small = np.nonzero(G.applies(boxes) & (cat >= 0) & (cat < model.n_cls))[0]
    img_of = np.array([dets[i]["image_id"] for i in small], np.int64)
    o = np.argsort(img_of, kind="mergesort")
    small = small[o]
    s = dict(image_id=img_of[o], category_id=cat[small], score=np.array([dets[i]["score"] for i in small], np.float32), pbox=boxes[small])
    ids, _ = D.group_by_image(s["image_id"])
    paths = [os.path.join(img_dir, file_of_id[int(i)]) for i in ids]
    k = predict_classes(model, s, paths, device=device, batch_images=batch_images, amp=amp, workers=workers)
    new = apply_classes(boxes[small], k)
    out = list(dets)
    for j, i in enumerate(small):
        out[i] = dict(dets[i], bbox=[float(v) for v in new[j]])
    return out, dict(n_dets=len(dets), n_considered=int(len(small)), class_freq=[float((k == c).mean()) for c in range(3)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("head", "box"))
    ap.add_argument("--samples", required=True)
    ap.add_argument("--split", default="train_sub")
    ap.add_argument("--dataset", default="aitodv2")
    ap.add_argument("--c", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-images", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--acc-samples", nargs=2, action="append", default=[], metavar=("SAMPLES", "SPLIT"))
    ap.add_argument("--infer", nargs=3, action="append", default=[], metavar=("PRED", "SPLIT", "NAME"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = os.path.dirname(os.path.abspath(a.out))
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(a.seed)
    img_dir, ann, fn, n_cls = _gt_info(a.dataset, a.split)
    model = make_model(a.arm, a.c, n_cls)
    s = D.load_samples(a.samples)
    ids, _ = D.group_by_image(s["image_id"])
    paths = [os.path.join(img_dir, fn[int(k)]) for k in ids]
    amp = not a.no_amp
    res = dict(arm=a.arm, c=a.c, lr=a.lr, epochs=a.epochs, seed=a.seed, n_params_trainable=n_params(model),
               samples=a.samples, samples_sha256=sha256(a.samples), n_samples=int(len(s["image_id"])))
    res.update(train(model, s, paths, lr=a.lr, epochs=a.epochs, batch_images=a.batch_images, seed=a.seed, device=device,
                     workers=a.workers, amp=amp, log=lambda m: print(m, flush=True)))
    wpath = os.path.join(out_dir, "lattice.pt")
    torch.save(dict(state_dict=model.state_dict(), arm=a.arm, c=a.c, n_cls=n_cls), wpath)
    res["weights_sha256"] = sha256(wpath)
    res["accuracy"] = {}
    for sp, split in [(a.samples, a.split)] + [tuple(x) for x in a.acc_samples]:
        q = D.load_samples(sp)
        di, _, dfn, _ = _gt_info(a.dataset, split)
        qp = [os.path.join(di, dfn[int(k)]) for k in D.group_by_image(q["image_id"])[0]]
        k = predict_classes(model, q, qp, device=device, batch_images=a.batch_images, amp=amp, workers=a.workers)
        res["accuracy"][split] = dict(accuracy_report(k, q, s), samples=sp)
        print(split, json.dumps(res["accuracy"][split]), flush=True)
    res["infer"] = {}
    for pred, split, name in a.infer:
        di, _, dfn, _ = _gt_info(a.dataset, split)
        dets = json.load(open(pred, encoding="utf-8"))
        new, st = refine_file(model, dets, dfn, di, device=device, batch_images=a.batch_images, amp=amp, workers=a.workers)
        path = os.path.join(out_dir, f"lattice_{name}.json")
        json.dump(new, open(path, "w", encoding="utf-8"))
        res["infer"][name] = dict(st, pred=pred, out=os.path.basename(path), out_sha256=sha256(path))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
