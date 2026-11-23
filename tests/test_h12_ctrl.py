"""H12 ctrl 每 epoch 存档适配层（geophys/adapters/dome_detr/epoch_ckpt.py）的测试。

假求解器按 Dome-DETR DetSolver.fit 的控制流（manifest dome.solver.fit_calls_train、resume_initial_eval、last_epoch_increment、
fit_evaluate_epoch）调用模块里的 evaluate；真实 Dome-DETR 的注册替换在子进程里核对（需要 env-dfine 与 third_party/Dome-DETR）。
"""
import os
import subprocess
import sys
import types
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "Dome-DETR"))   # 包的 __init__ 导入 export_eval，需要 Dome 的 src
os.environ.pop("GEOPHYS_SAVE_EVERY_EPOCH", None)

from geophys.adapters.dome_detr import epoch_ckpt as E  # noqa: E402  未设环境变量：install 不做任何事


def fake_world(resume_epoch, epoches, fail_at=None):
    mod = types.SimpleNamespace(calls=[])

    def evaluate(module):
        mod.calls.append(module.last_epoch)
        return {"ap": 0.1}, None
    mod.evaluate = evaluate

    class Base:
        def __init__(self):
            self.output_dir = Path("/out")

        def train(self):
            self.last_epoch = -1                     # _setup：cfg.last_epoch 默认 −1
            if resume_epoch is not None:
                self.last_epoch = resume_epoch       # -r 恢复

        def state_dict(self):
            return {"last_epoch": self.last_epoch}

        def fit(self):
            self.train()
            if self.last_epoch > 0:
                mod.evaluate(self)                   # 续训起点评测
            for epoch in range(self.last_epoch + 1, epoches):
                if fail_at == epoch:
                    raise RuntimeError("boom")
                self.last_epoch += 1                 # 训练与学习率步进之后
                mod.evaluate(self)
    return mod, Base


def run(resume_epoch, epoches, fail_at=None):
    mod, Base = fake_world(resume_epoch, epoches, fail_at)
    saved = []
    S = E.make_subclass(Base, mod, lambda state, path: saved.append((state["last_epoch"], path.name)))
    orig = mod.evaluate
    err = None
    try:
        S().fit()
    except RuntimeError as e:
        err = e
    assert mod.evaluate is orig, "fit 结束后必须恢复原 evaluate"
    return mod.calls, saved, err


def test_resume_saves_only_extra_epochs():
    calls, saved, _ = run(11, 14)
    assert calls == [11, 12, 13], calls                                  # 起点评测 + 2 个额外 epoch
    assert saved == [(12, "epoch0012.pth"), (13, "epoch0013.pth")], saved  # 起点（= 输入检查点）不存


def test_fresh_training_saves_every_epoch():
    calls, saved, _ = run(None, 3)
    assert calls == [0, 1, 2] and [n for _, n in saved] == ["epoch0000.pth", "epoch0001.pth", "epoch0002.pth"], saved


def test_evaluate_restored_on_exception():
    calls, saved, err = run(11, 14, fail_at=13)
    assert isinstance(err, RuntimeError) and saved == [(12, "epoch0012.pth")], (err, saved)


def test_no_output_dir_no_save():
    mod, Base = fake_world(11, 13)
    saved = []
    S = E.make_subclass(Base, mod, lambda s, p: saved.append(p))
    s = S()
    s.output_dir = None
    s.fit()
    assert saved == [] and mod.calls == [11, 12]


def _dome_probe(env_value):
    code = (
        "import os,sys;sys.path.insert(0,os.path.join(r'%s','third_party','Dome-DETR'));sys.path.insert(0,r'%s');"
        "import src.solver as S, src.solver.det_solver as D;orig=D.evaluate;"
        "import geophys.adapters.dome_detr;T=S.TASKS['detection'];"
        "print(T.__name__, issubclass(T, D.DetSolver), D.evaluate is orig)" % (ROOT, ROOT))
    env = dict(os.environ)
    env.pop(E.ENV, None)
    if env_value is not None:
        env[E.ENV] = env_value
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.strip().splitlines()[-1]


def test_dome_tasks_replaced_only_with_env():
    assert _dome_probe("1") == "EpochCkptDetSolver True True"
    assert _dome_probe(None) == "DetSolver True True"
    assert _dome_probe("0") == "DetSolver True True"


def test_select_ctrl_rule_and_cli():
    import json
    import tempfile
    from experiments.h12 import select_ctrl as SC
    assert SC.select({11: 0.10, 12: 0.12, 13: 0.11}) == 12
    assert SC.select({11: 0.10, 12: 0.12, 13: 0.12}) == 12          # 并列取额外轮数少者
    assert SC.select({11: 0.12, 12: 0.12, 13: 0.11}) == 11          # 起点并列 → 起点（ctrl = orig）
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ckpt")
        os.makedirs(ck)
        for e in (12, 13):
            open(os.path.join(ck, f"epoch{e:04d}.pth"), "w").close()
        start_ckpt = os.path.join(d, "best_stg2.pth")
        open(start_ckpt, "w").close()
        cands = []
        for e, v in ((11, 0.10), (12, 0.09), (13, 0.105)):
            pth = os.path.join(d, f"m{e}.json")
            json.dump({"metrics": {"AP_verytiny": v}}, open(pth, "w"))
            cands += ["--cand", f"{e}={pth}"]
        out = os.path.join(d, "out", "metrics.json")
        SC.main(cands + ["--start", "11", "--start-ckpt", start_ckpt, "--ckpt-dir", ck, "--seed", "1", "--out", out])
        r = json.load(open(out))
        assert r["selected_epoch"] == 13 and r["selected_ckpt"].endswith("epoch0013.pth") and not r["selected_is_start"], r
        SC.main(cands[:2] + ["--start", "11", "--start-ckpt", start_ckpt, "--ckpt-dir", ck, "--seed", "1", "--out", out])
        r = json.load(open(out))
        assert r["selected_is_start"] and r["selected_ckpt"] == start_ckpt, r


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
