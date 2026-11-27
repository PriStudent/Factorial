"""启动器与命令生成器的测试（不需要 PyTorch：只测参数解析与命令内容）。"""
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import launch_detr  # noqa: E402
import make_cmd  # noqa: E402

CFG = "configs/dome/Dome-M-AITOD-nwdcost.yml"


def build(args):
    import argparse
    ap = argparse.ArgumentParser()
    for k in ("--family", "--config", "--dataset", "--mode", "--run-dir", "--ckpt"):
        ap.add_argument(k)
    ap.add_argument("--protocol", default="controlled")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ngpu", type=int, default=1)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--port-offset", type=int, default=0)
    ap.add_argument("-u", "--update", nargs="*")
    ap.add_argument("--resume")
    ap.add_argument("--save-every-epoch", action="store_true")
    ap.add_argument("--lattice-export", action="store_true")
    return make_cmd.build(ap.parse_args(args), "/data")


def test_controlled_train_uses_holdout_not_test():
    c = build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "train", "--seed", "2", "--run-dir", "/r"])
    s = " ".join(c)
    assert "train_sub.json" in s and "holdout.json" in s and "test.json" not in s, s     # D-AITOD-3
    assert "--master_port=29502" in s and "--output-dir /r/ckpt" in s
    assert "GEOPHYS_PRED_OUT" not in s


def test_official_train_uses_test_as_val():
    s = " ".join(build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "train", "--seed", "0",
                        "--protocol", "official", "--run-dir", "/r"]))
    assert "annotations/trainval.json" in s and "annotations/test.json" in s


def test_test_mode_exports_and_visdrone_evaluator():
    c = build(["--family", "dome", "--config", CFG, "--dataset", "visdrone", "--mode", "test", "--seed", "0",
               "--ckpt", "x.pth", "--run-dir", "/r"])
    assert c[:2] == ["env", "GEOPHYS_PRED_OUT=/r/predictions_test.json"]
    s = " ".join(c)
    assert "--test-only -r x.pth" in s and "evaluator.type=VisdroneCocoEvaluator" in s and "train_dataloader" not in s


def test_holdout_eval_split():
    c = build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "test", "--seed", "0",
               "--ckpt", "x.pth", "--run-dir", "/r", "--eval-split", "holdout"])
    s = " ".join(c)
    assert "predictions_holdout.json" in s and "holdout.json" in s and "test.json" not in s, s


def test_butr_visdrone_refused():
    try:
        build(["--family", "butr", "--config", CFG, "--dataset", "visdrone", "--mode", "train", "--seed", "0", "--run-dir", "/r"])
        raise AssertionError("应拒绝 BUTR × VisDrone（D-VIS-2）")
    except SystemExit:
        pass


def test_launcher_parse():
    assert launch_detr.parse(["--repo", "dome", "--", "-c", "a.yml", "--seed", "0"]) == ("dome", ["-c", "a.yml", "--seed", "0"])
    for bad in (["--repo", "dome", "-c", "a.yml"], ["--repo", "dome", "--", "--seed", "0"]):
        try:
            launch_detr.parse(bad)
            raise AssertionError(f"应拒绝 {bad}")
        except SystemExit:
            pass


def test_bare_exit_is_failure():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for body, want in (("exit()\n", 1), ("import sys; sys.exit(0)\n", 1), ("import sys; sys.exit(3)\n", 3), ("x = 1\n", None)):
            p = os.path.join(d, "train.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(body)
            try:
                launch_detr.run_train(p)
                got = None
            except SystemExit as e:
                got = e.code if isinstance(e.code, int) else 1     # 字符串退出码 → 进程退出码 1
            assert got == want, (body, got)



def test_test_mode_train_probe_split():
    """H10：train_probe 只换评测划分（图像在 trainval 目录），预测文件名带划分名。"""
    s = " ".join(build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "test", "--seed", "0",
                        "--eval-split", "train_probe", "--ckpt", "/c.pth", "--run-dir", "/r"]))
    assert "work/aitodv2/train_probe.json" in s and "images/trainval" in s and "test.json" not in s, s
    assert "predictions_train_probe.json" in s


def test_test_mode_train_sub_split():
    """H12 步骤 1：在训练划分上导出预测（精修头的训练样本），预测文件名带划分名，不碰 test/holdout。"""
    s = " ".join(build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "test", "--seed", "1",
                        "--eval-split", "train_sub", "--ckpt", "/c.pth", "--run-dir", "/r"]))
    assert "annotations/train_sub.json" in s and "images/trainval" in s and "test.json" not in s and "holdout.json" not in s, s
    assert "predictions_train_sub.json" in s

def test_train_resume_and_save_every_epoch():
    """H12 ctrl：训练模式续训 = Dome 的 -r；每 epoch 存档经环境变量打开；划分仍是受控协议。"""
    c = build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "train", "--seed", "1",
               "--resume", "/o/ckpt/best_stg2.pth", "--save-every-epoch", "--run-dir", "/r", "-u", "epoches=14"])
    assert c[:2] == ["env", "GEOPHYS_SAVE_EVERY_EPOCH=1"], c[:3]
    s = " ".join(c)
    assert " -r /o/ckpt/best_stg2.pth " in s and "--test-only" not in s and "GEOPHYS_PRED_OUT" not in s, s
    assert "train_sub.json" in s and "holdout.json" in s and "test.json" not in s and s.endswith("epoches=14"), s


def test_train_without_resume_unchanged():
    s = " ".join(build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "train", "--seed", "0", "--run-dir", "/r"]))
    assert " -r " not in s and not s.startswith("env"), s


def test_resume_refused_in_test_mode():
    for extra in (["--resume", "/x.pth"], ["--save-every-epoch"]):
        try:
            build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "test", "--seed", "0",
                   "--ckpt", "/c.pth", "--run-dir", "/r"] + extra)
        except SystemExit:
            continue
        raise AssertionError(f"{extra} 在 --mode test 下应被拒绝")


def test_lattice_export_only_in_test_mode():
    """H14：--lattice-export 在 test 模式下加 GEOPHYS_LATTICE_EXPORT=1（与 GEOPHYS_PRED_OUT 一起）；train 模式拒绝。"""
    c = build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "test", "--seed", "0",
               "--ckpt", "/c.pth", "--eval-split", "holdout", "--run-dir", "/r", "--lattice-export"])
    assert c[0] == "env" and "GEOPHYS_LATTICE_EXPORT=1" in c[:4] and any(x.startswith("GEOPHYS_PRED_OUT=") for x in c[:4]), c[:4]
    try:
        build(["--family", "dome", "--config", CFG, "--dataset", "aitodv2", "--mode", "train", "--seed", "0", "--run-dir", "/r", "--lattice-export"])
    except SystemExit:
        return
    raise AssertionError("--lattice-export 在 --mode train 下应被拒绝")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        try:
            f()
            print("PASS", f.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {f.__name__}: {e!r}")
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    sys.exit(1 if failed else 0)
