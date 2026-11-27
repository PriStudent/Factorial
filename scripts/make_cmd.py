"""为 DETR 系实验（Dome-DETR 基线、BUTR 重建版、本方法）生成并执行训练/测试命令。

所有数据路径、验证集选择、输出位置、预测导出都由这里统一决定，保证基线与本方法只差配置文件。
必须经 run.py 调用（{run_dir} 由 run.py 替换）：

  # 训练（受控协议：训练期验证用留出集，D-AITOD-3）
  python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "val=holdout" -- \\
      python scripts/make_cmd.py --family dome --config third_party/Dome-DETR/configs/dome/Dome-M-AITOD.yml \\
      --dataset aitodv2 --protocol controlled --mode train --seed 0 --ngpu 4 --run-dir {run_dir} --exec
  # 测试（在 test 上评测一次并导出预测）
  python scripts/run.py --phase P0 --hypothesis H0 --seed 0 --note "test, last.pth" -- \\
      python scripts/make_cmd.py ... --mode test --ckpt outputs/<训练实验ID>/ckpt/last.pth --run-dir {run_dir} --exec

不加 --exec 只打印命令（用于检查）。展开后的命令同时写入 <run_dir>/command.txt。
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pjoin(*parts):
    """生成命令里的路径一律用正斜杠（Windows 的 Python 也接受），保证命令在各平台一致。"""
    return os.path.join(*parts).replace("\\", "/")

# 每个数据集的规范文件（data/manifest.yaml）。split -> (图像目录, 标注文件)
SPLITS = {
    "aitodv2": {"trainval": ("coco/aitodv2/images/trainval", "coco/aitodv2/annotations/trainval.json"),
                "train_sub": ("coco/aitodv2/images/trainval", "coco/aitodv2/annotations/train_sub.json"),
                "holdout": ("coco/aitodv2/images/trainval", "coco/aitodv2/annotations/holdout.json"),
                "test": ("coco/aitodv2/images/test", "coco/aitodv2/annotations/test.json"),
                # H10 训练图像探针：train_sub 的 701 张（scripts/data/make_probe.py，seed 0）；只用于诊断，不得调参/选模
                "train_probe": ("coco/aitodv2/images/trainval", "work/aitodv2/train_probe.json")},
    "visdrone": {"trainval": ("coco/visdrone/images/trainval", "coco/visdrone/annotations/trainval.json"),
                 "train_sub": ("coco/visdrone/images/trainval", "coco/visdrone/annotations/train_sub.json"),
                 "holdout": ("coco/visdrone/images/trainval", "coco/visdrone/annotations/holdout.json"),
                 "test": ("coco/visdrone/images/test", "coco/visdrone/annotations/test.json"),
                 # 官方 val（548 张）：Dome-DETR 的 README 与训练日志在这个划分上评测；由 scripts/data/subset_coco.py 从 trainval 取出
                 "val": ("coco/visdrone/images/trainval", "work/visdrone/val.json")},
}


def build(a, data_root):
    if a.dataset not in SPLITS:
        raise SystemExit(f"--dataset 只支持 {sorted(SPLITS)}（其他数据集用各自官方工具，见 DATA_PROTOCOL 第 5 节）")
    sp = SPLITS[a.dataset]
    if a.mode == "train":
        tr, va = ("train_sub", "holdout") if a.protocol == "controlled" else ("trainval", "test")
    else:
        tr, va = None, a.eval_split          # 调参阶段用 holdout，最终报告用 test
    upd = []

    def setds(loader, split):
        img, ann = sp[split]
        upd.append(f"{loader}.dataset.img_folder={pjoin(data_root, img)}")
        upd.append(f"{loader}.dataset.ann_file={pjoin(data_root, ann)}")

    if a.family == "butr" and a.dataset == "visdrone":
        raise SystemExit("BUTR × VisDrone 不在对比范围：其测试标注做法未公开（D-VIS-2）")
    if tr:
        setds("train_dataloader", tr)
    setds("val_dataloader", va)
    if a.dataset == "visdrone" and a.mode == "test":
        upd.append("evaluator.type=VisdroneCocoEvaluator")      # 统一评测规则（D-VIS-1，F20）
    if a.mode == "train" and a.epochs:
        upd.append(f"epoches={a.epochs}")                      # 仅用于冒烟测试；正式实验不得改
    upd += a.update or []

    rd = a.run_dir
    inner = ["-c", a.config, "--seed", str(a.seed), "--output-dir", pjoin(rd, "ckpt")]
    if a.mode == "test":
        if not a.ckpt:
            raise SystemExit("--mode test 需要 --ckpt")
        if a.resume or a.save_every_epoch:
            raise SystemExit("--resume / --save-every-epoch 只用于 --mode train")
        inner += ["--test-only", "-r", a.ckpt]
    elif a.resume:
        inner += ["-r", a.resume]                               # Dome-DETR 自己的续训（H12 ctrl）
    inner += ["-u"] + upd
    env_vars = []
    if a.mode == "test":
        env_vars.append(f"GEOPHYS_PRED_OUT={pjoin(rd, f'predictions_{a.eval_split}.json')}")
    if a.lattice_export:
        if a.mode != "test":
            raise SystemExit("--lattice-export 只用于 --mode test")
        env_vars.append("GEOPHYS_LATTICE_EXPORT=1")              # geophys/adapters/dome_detr/lattice_export.py（H14）
    if a.save_every_epoch:
        env_vars.append("GEOPHYS_SAVE_EVERY_EPOCH=1")            # geophys/adapters/dome_detr/epoch_ckpt.py
    env = ["env"] + env_vars if env_vars else []
    launcher = ["torchrun", f"--nproc_per_node={a.ngpu}", f"--master_port={29500 + a.port_offset + a.seed}",
                pjoin(ROOT, "scripts", "launch_detr.py"), "--repo", a.family, "--"]
    return env + launcher + inner


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["dome", "butr"], required=True)
    p.add_argument("--config", required=True, help="相对项目根目录的配置文件")
    p.add_argument("--dataset", required=True)
    p.add_argument("--protocol", choices=["controlled", "official"], default="controlled")
    p.add_argument("--mode", choices=["train", "test"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ngpu", type=int, default=1)
    p.add_argument("--ckpt")
    p.add_argument("--eval-split", choices=["test", "holdout", "val", "train_probe", "train_sub"], default="test", help="--mode test 时评测哪个划分（val 只有 VisDrone，仅用于复现公开权重；train_probe 只有 AI-TOD，仅 H10 诊断；train_sub 只用于生成 H12 精修头的训练样本，不得用于评测结论）")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--epochs", type=int, help="只用于冒烟测试")
    p.add_argument("--resume", help="--mode train：从该检查点续训（Dome-DETR 的 -r；恢复模型、EMA、优化器、调度器与 last_epoch）。"
                   "续训到的总轮数由 -u epoches=<总数> 给出（H12 ctrl）")
    p.add_argument("--save-every-epoch", action="store_true", help="--mode train：每个训练 epoch 之后另存 ckpt/epoch<编号>.pth（H12 ctrl 选模用）")
    p.add_argument("--lattice-export", action="store_true", help="--mode test：导出的预测中，边长 < 16 px 的框附带每条边的整数格概率（H14）")
    p.add_argument("--port-offset", type=int, default=0)
    p.add_argument("-u", "--update", nargs="*", help="附加覆盖项（写进 command.txt，正式实验应为空）")
    p.add_argument("--exec", action="store_true")
    a = p.parse_args(argv)
    if not os.path.isfile(os.path.join(ROOT, a.config)) and not os.path.isfile(a.config):
        raise SystemExit(f"配置不存在：{a.config}")
    data_root = os.path.abspath(os.environ.get("GEOPHYS_DATA", os.path.join(ROOT, "data")))
    cmd = build(a, data_root)
    line = " ".join(shlex.quote(c) for c in cmd)
    print(line)
    if a.exec:
        os.makedirs(a.run_dir, exist_ok=True)
        with open(os.path.join(a.run_dir, "command.txt"), "w", encoding="utf-8") as f:
            f.write(line + "\n")
        sys.stdout.flush()
        if os.name == "nt":
            # Windows 的 os.execvp 不会传回子进程退出码（失败的训练会被记成成功），改用 subprocess。
            # 没有 env 命令：把前缀 VAR=value 转成环境变量。torch 2.5 的 Windows 版没有 libuv，须 USE_LIBUV=0。
            child_env = dict(os.environ, USE_LIBUV=os.environ.get("USE_LIBUV", "0"))
            argv = list(cmd)
            if argv[0] == "env":
                argv.pop(0)
                while argv and "=" in argv[0] and not argv[0].startswith("-"):
                    k, v = argv.pop(0).split("=", 1)
                    child_env[k] = v
            if argv[0] == "torchrun":
                # torch 2.5 的 torchrun（static_tcp_rendezvous）固定用 libuv，Windows 版没有且不读 USE_LIBUV。
                # 单卡时绕开 torchrun，直接运行启动器。不设 RANK 等变量：Windows 的默认进程组只有 CPU 的 gloo，
                # DDP 会报 "No backend type associated with device type cuda"；Dome-DETR 的 setup_distributed
                # 在 env:// 初始化失败时走"未初始化分布式"分支，warp_model 随之不包 DDP（单进程单卡）。
                nproc = int(argv[1].split("=", 1)[1])
                if nproc != 1:
                    raise SystemExit("Windows 上只支持 --ngpu 1（无 NCCL；torchrun 在此 torch 版本不可用）")
                argv = [sys.executable] + argv[3:]
            return subprocess.call(argv, env=child_env)
        os.execvp(cmd[0], cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
