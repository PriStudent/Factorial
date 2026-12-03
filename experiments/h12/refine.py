"""H12 精修头的训练与推理（设计第 3 节）。head / box / feat 三个臂只有窗口输入不同，批次组成、优化器、调度完全相同。

训练：AdamW（权重衰减 1e-4）、按迭代余弦退火到 0、固定 epoch 数（设计 8）、混合精度（fp16 autocast + GradScaler）、
  smooth L1（β = 0.1，4 项等权，对未裁剪的输出）。批次 = 一个随机排列中连续的 --batch-images 张图上的全部训练样本；
  排列由 numpy default_rng(--seed) 产生，初始化由 torch.manual_seed(--seed) 决定（头种子）。
  box 臂不读图像（窗口全 0），批次组成与 head 相同；feat 臂每批先在 fp32、no_grad 下跑冻结骨干（时间单独记 t_backbone_s）。
推理：预测文件中边长 < 16 px 的预测换成精修后的框（输出裁剪到 [−0.5, 0.5] 再解码），其余预测、分数、类别、数量都不变。
可复现性：CPU 上固定种子两次训练逐位相同（tests/test_h12.py）；CUDA 上 grid_sample 的反向用原子加，feat 臂（对特征求梯度）
  不保证逐位可复现（head/box 臂不对窗口求梯度）。

  python scripts/run.py --phase P2 --hypothesis H12 --seed 0 --note "..." -- python -m experiments.h12.refine train \\
      --arm head --samples outputs/<id>/samples.npz --c 3 --lr 1e-3 --ckpt <best_stg2.pth> \\
      --infer <predictions_holdout.json> holdout holdout --out {out}
  python scripts/run.py ... -- python -m experiments.h12.refine infer --weights outputs/<id>/head.pt \\
      --pred <predictions_test.json> --split test --name test --ckpt <best_stg2.pth> --out {out}
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from eval.evaluate import sha256  # noqa: E402
from experiments.h12 import data as D  # noqa: E402
from experiments.h12 import dome_backbone as DB  # noqa: E402
from experiments.h12 import geometry as G  # noqa: E402
from experiments.h12.model import Refiner, n_params  # noqa: E402

WEIGHT_DECAY = 1e-4
BETA = 0.1


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(device, amp):
    if not amp:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)


class Prep:
    """一批图像的公共输入：head 用原图（逐张，尺寸可不同）；feat 用 Dome 预处理的 800×800 输入上的降维骨干特征
    （降维层可训练，所以在调用方的 autocast/grad 上下文里算）。"""

    def __init__(self, model, imgs, backbone, device, timer):
        self.model, self.device, self.img, self.red, self.scale = model, device, None, None, None
        if model.arm == "box":
            return
        if model.arm == "head":
            self.img = [DB.to_float(x.to(device, non_blocking=True)) for x in imgs]
            return
        x = DB.to_float(torch.stack([t for t, _ in imgs]).to(device, non_blocking=True))
        self.scale = [(DB.INPUT_SIZE[0] / w, DB.INPUT_SIZE[1] / h) for _, (w, h) in imgs]
        if model.arm == "comb":                                   # section 13.5: head part from the Dome-resized tensor, at scaled coords
            self.img = [x[i] for i in range(x.shape[0])]
        _sync(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            feats = backbone(x)
        _sync(device)
        timer[0] += time.perf_counter() - t0
        self.red = model.reduce_feats(feats)

    def windows(self, b, xywh):
        if self.model.arm == "head":
            return self.model.windows(xywh, image=self.img[b])
        if self.model.arm == "feat":
            return self.model.windows(xywh, reduced=[r[b] for r in self.red], scale=self.scale[b])
        if self.model.arm == "comb":
            return self.model.windows(xywh, image=self.img[b], reduced=[r[b] for r in self.red], scale=self.scale[b], parts=True)
        return self.model.windows(xywh, device=self.device)


def train(model, samples, paths, *, lr, epochs, batch_images, seed, device, backbone=None, workers=0, amp=True, log=print):
    """samples：load_samples 的结果（按图像排序）；paths：与 group_by_image 的唯一图像顺序一致的图像路径。返回每 epoch 平均损失与计时。"""
    ids, offs = D.group_by_image(samples["image_id"])
    assert len(ids) == len(paths)
    tgt = torch.as_tensor(G.encode(samples["pbox"], samples["gbox"], model.c), dtype=torch.float32)
    scal = torch.as_tensor(G.scalars(samples["pbox"], samples["score"]))
    cls = torch.as_tensor(samples["category_id"], dtype=torch.long)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    steps = epochs * math.ceil(len(ids) / batch_images)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    rng = np.random.default_rng(seed)
    hist, timer, t_start = [], [0.0], time.perf_counter()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for idx, imgs in D.loader(paths, D.epoch_batches(len(ids), batch_images, rng), D.MODE[model.arm], workers):
            sel = torch.as_tensor(np.concatenate([np.arange(*offs[i]) for i in idx]))
            with _autocast(device, amp):
                prep = Prep(model, imgs, backbone, device, timer)
                win = torch.cat([prep.windows(b, samples["pbox"][offs[i][0]:offs[i][1]]) for b, i in enumerate(idx)])
                out = model(win, scal[sel].to(device), cls[sel].to(device))
            loss = F.smooth_l1_loss(out.float(), tgt[sel].to(device), beta=BETA)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()) * len(sel)
            n += len(sel)
        hist.append(tot / max(n, 1))
        log(f"epoch {ep}: loss {hist[-1]:.6f} ({time.perf_counter() - t_start:.0f} s)")
    return dict(loss_per_epoch=hist, t_train_s=time.perf_counter() - t_start, t_backbone_s=timer[0], steps=steps)


@torch.no_grad()
def refine(model, dets, file_of_id, img_dir, *, device, backbone=None, batch_images=8, workers=0, amp=True, chunk=256):
    """返回 (新预测列表, 统计)。只改 sqrt(w·h) < 16 px 的预测的 bbox。"""
    model.to(device).eval()
    boxes = np.array([d["bbox"] for d in dets], np.float64).reshape(-1, 4)
    cat = np.array([d["category_id"] for d in dets], np.int64)
    cand = G.applies(boxes)
    known = cand & (cat >= 0) & (cat < model.n_cls)         # 类别嵌入只有 n_cls 项；检测器的第 9 个输出（id 8）在 AI-TOD-v2 没有标注，头没见过 → 不精修
    n_unknown = int((cand & ~known).sum())
    small = np.nonzero(known)[0]
    img_of = np.array([dets[i]["image_id"] for i in small], np.int64)
    order = np.argsort(img_of, kind="mergesort")
    small, img_of = small[order], img_of[order]
    ids, offs = D.group_by_image(img_of)
    scal = G.scalars(boxes[small], np.array([dets[i]["score"] for i in small], np.float32))
    cls = np.array([dets[i]["category_id"] for i in small], np.int64)
    paths = [os.path.join(img_dir, file_of_id[int(i)]) for i in ids]
    batches = [list(range(i, min(i + batch_images, len(ids)))) for i in range(0, len(ids), batch_images)]
    raw = np.zeros((len(small), 4))
    timer, t0 = [0.0], time.perf_counter()
    for idx, imgs in D.loader(paths, batches, D.MODE[model.arm], workers):
        with _autocast(device, amp):
            prep = Prep(model, imgs, backbone, device, timer)
            for b, i in enumerate(idx):
                lo, hi = offs[i]
                for a in range(lo, hi, chunk):
                    z = min(a + chunk, hi)
                    win = prep.windows(b, boxes[small[a:z]])
                    raw[a:z] = model(win, torch.as_tensor(scal[a:z], device=device),
                                     torch.as_tensor(cls[a:z], device=device)).float().cpu().numpy()
    new = G.decode(boxes[small], raw, model.c)
    out = list(dets)
    for k, i in enumerate(small):
        out[i] = dict(dets[i], bbox=[float(v) for v in new[k]])
    stats = dict(n_dets=len(dets), n_refined=int(len(small)), n_skipped_unknown_class=n_unknown, n_images_refined=int(len(ids)),
                 frac_clipped=float((np.abs(raw) > G.CLIP).any(axis=1).mean()) if len(raw) else 0.0,
                 mean_abs_raw=[float(v) for v in np.abs(raw).mean(axis=0)] if len(raw) else None,
                 t_refine_s=time.perf_counter() - t0, t_backbone_s=timer[0])
    return out, stats


def _device(s):
    return torch.device(s if s != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))


def _gt_info(dataset, split):
    img_dir, ann = D.split_paths(dataset, split)
    gt = json.load(open(ann, encoding="utf-8"))
    return img_dir, ann, D.file_names(gt), max(c["id"] for c in gt["categories"]) + 1


def _infer_one(model, pred, dataset, split, name, out_dir, device, backbone, a):
    img_dir, ann, fn, _ = _gt_info(dataset, split)
    dets = json.load(open(pred, encoding="utf-8"))
    new, st = refine(model, dets, fn, img_dir, device=device, backbone=backbone, batch_images=a.batch_images,
                     workers=a.workers, amp=not a.no_amp)
    del dets
    path = os.path.join(out_dir, f"refined_{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(new, f)
    return dict(st, pred=pred, pred_sha256=sha256(pred), split=split, image_list=ann, out=os.path.basename(path), out_sha256=sha256(path))


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "infer"):
        q = sub.add_parser(name)
        q.add_argument("--dataset", default="aitodv2")
        q.add_argument("--ckpt", help="检测器 best_stg2.pth（feat 臂必需；其他臂只记录）")
        q.add_argument("--config", default=DB.DEFAULT_CONFIG)
        q.add_argument("--batch-images", type=int, default=8)
        q.add_argument("--workers", type=int, default=4)
        q.add_argument("--no-amp", action="store_true")
        q.add_argument("--device", default="auto")
        q.add_argument("--gpu-mem-fraction", type=float, default=0.6, help="本机显卡同时驱动桌面，限制显存占用")
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--out", required=True)
    t = sub.choices["train"]
    t.add_argument("--arm", required=True, choices=("head", "box", "feat"))
    t.add_argument("--samples", required=True)
    t.add_argument("--split", default="train_sub", help="样本所在划分（取图像目录与文件名）")
    t.add_argument("--c", type=float, required=True)
    t.add_argument("--lr", type=float, required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--pos", action="store_true", help="P3-3：加中心热图分支")
    t.add_argument("--infer", nargs=3, action="append", default=[], metavar=("PRED", "SPLIT", "NAME"),
                   help="训练后立即对该预测文件推理（可重复）")
    i = sub.choices["infer"]
    i.add_argument("--weights", required=True)
    i.add_argument("--pred", required=True)
    i.add_argument("--split", required=True)
    i.add_argument("--name", required=True)
    a = p.parse_args(argv)
    device = _device(a.device)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_fraction, device)
    torch.backends.cudnn.benchmark = False
    if a.cmd == "train":
        torch.manual_seed(a.seed)
        img_dir, ann, fn, n_cls = _gt_info(a.dataset, a.split)
        model = Refiner(a.arm, a.c, n_cls, a.pos)
    else:
        w = torch.load(a.weights, map_location="cpu", weights_only=False)
        model = Refiner(w["arm"], w["c"], w["n_cls"], w.get("pos", False))
        model.load_state_dict(w["state_dict"])
    backbone = None
    if model.arm == "feat":
        if not a.ckpt:
            raise SystemExit("feat 臂需要 --ckpt（检测器 best_stg2.pth）")
        backbone = DB.load_backbone(a.ckpt, device, a.config)
    res = dict(cmd=a.cmd, arm=model.arm, pos=model.pos, c=model.c, n_cls=model.n_cls, seed=a.seed, device=str(device),
               gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None, amp=not a.no_amp,
               batch_images=a.batch_images, ckpt=a.ckpt, ckpt_sha256=sha256(a.ckpt) if a.ckpt else None,
               n_params_trainable=n_params(model))
    if a.cmd == "train":
        s = D.load_samples(a.samples)
        ids, _ = D.group_by_image(s["image_id"])
        paths = [os.path.join(img_dir, fn[int(k)]) for k in ids]
        h = train(model, s, paths, lr=a.lr, epochs=a.epochs, batch_images=a.batch_images, seed=a.seed, device=device,
                  backbone=backbone, workers=a.workers, amp=not a.no_amp, log=lambda m: print(m, flush=True))
        wpath = os.path.join(out_dir, "head.pt")
        torch.save(dict(state_dict=model.state_dict(), arm=model.arm, pos=model.pos, c=model.c, n_cls=model.n_cls, lr=a.lr, seed=a.seed,
                        epochs=a.epochs, samples_sha256=sha256(a.samples), ckpt=a.ckpt), wpath)
        res.update(h, lr=a.lr, epochs=a.epochs, samples=a.samples, samples_sha256=sha256(a.samples), n_samples=int(len(s["image_id"])),
                   n_images=int(len(ids)), weights="head.pt", weights_sha256=sha256(wpath), infer={})
        for pred, split, name in a.infer:
            res["infer"][name] = _infer_one(model, pred, a.dataset, split, name, out_dir, device, backbone, a)
            print(name, json.dumps({k: res["infer"][name][k] for k in ("n_refined", "frac_clipped", "t_refine_s")}), flush=True)
    else:
        res.update(weights=a.weights, weights_sha256=sha256(a.weights), infer={})
        res["infer"][a.name] = _infer_one(model, a.pred, a.dataset, a.split, a.name, out_dir, device, backbone, a)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
