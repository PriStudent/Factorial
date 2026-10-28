"""DETR 系（Dome-DETR、BUTR 重建版）统一启动器：先注册本项目组件，再原样运行该仓库的 train.py。

  torchrun --nproc_per_node=4 scripts/launch_detr.py --repo dome -- -c <配置> --seed 0 [-u ...]
  torchrun --nproc_per_node=4 scripts/launch_detr.py --repo butr -- -c <配置> --test-only -r <权重>

--repo dome → third_party/Dome-DETR（锁定提交）；--repo butr → work/butr_rebuilt（scripts/baselines/reconstruct_butr.sh 生成）。
基线与本方法走同一个启动器、同一份评测导出代码，差异只在配置文件 —— 这是“受控对比”的前提。
设置 GEOPHYS_PRED_OUT=<路径.json> 时，评测结束后导出全部预测（geophys/adapters/dome_detr/export_eval.py）。

⚠ 状态：需要 GPU 服务器与 env-dfine，本环境【未运行过】。参数解析部分由 tests/test_launch.py 测试。
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPOS = {
    "dome": os.path.join(ROOT, "third_party", "Dome-DETR"),
    "butr": os.environ.get("GEOPHYS_BUTR_DIR", os.path.join(ROOT, "work", "butr_rebuilt")),
}


def parse(argv):
    if "--" not in argv:
        raise SystemExit("用法：launch_detr.py --repo <dome|butr> -- <train.py 参数>")
    i = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--repo", choices=sorted(REPOS), required=True)
    a = p.parse_args(argv[:i])
    rest = argv[i + 1:]
    if "-c" not in rest and "--config" not in rest:
        raise SystemExit("train.py 参数中缺少 -c <配置>")
    return a.repo, rest


def main(argv=None):
    repo, rest = parse(sys.argv[1:] if argv is None else argv)
    rdir = REPOS[repo]
    if not os.path.isfile(os.path.join(rdir, "train.py")):
        raise SystemExit(f"找不到 {rdir}/train.py（Dome-DETR 未拉取，或 BUTR 未重建）")
    if repo == "butr" and not os.path.isfile(os.path.join(rdir, "RECONSTRUCTED.json")):
        raise SystemExit(f"{rdir} 不是 reconstruct_butr.sh 生成的目录")
    sys.path.insert(0, rdir)
    sys.path.insert(0, ROOT)
    import geophys.adapters.dome_detr  # noqa: F401  注册 NWDHungarianMatcher 与导出评测器
    sys.argv = [os.path.join(rdir, "train.py")] + rest
    run_train(sys.argv[0])


def run_train(path):
    """两个仓库里唯一不带退出码的退出是 HGNetV2 加载预训练权重失败时的 exit()（Dome-DETR hgnetv2.py:554），
    退出码为 0，run.py 会把没训练的运行记成成功；正常结束不会抛 SystemExit，所以 0/None 一律按失败处理。"""
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        if e.code in (None, 0):
            raise SystemExit(f"{path} 调用了 exit() 但没有给出非零退出码（例如 HGNetV2 预训练权重加载失败），按失败处理") from e
        raise


if __name__ == "__main__":
    main()
