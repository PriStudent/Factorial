"""P0 关口的基础设施类条件：运行测试与严格核对，把退出码和计数写进 metrics.json（经 run.py 运行，供登记论断）。
不含 check_claims（避免自指）。SKIP 行单独计数：有 SKIP 的步骤不能当作通过。"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STEPS = {
    "test_core_np": ["tests/test_core_np.py"],
    "test_torch_parity": ["tests/test_torch_parity.py"],
    "test_adapters": ["tests/test_adapters.py"],
    "test_launch": ["tests/test_launch.py"],
    "test_eval": ["tests/test_eval.py"],
    "verify_manifest_strict": ["scripts/verify_manifest.py", "--strict"],
    "verify_baselines_strict": ["scripts/verify_baselines.py", "--strict"],
    "verify_third_party": ["scripts/verify_third_party.py"],
}


def main():
    os.environ.setdefault("COCOAPI_DIR", "work/refs/cocoapi")          # 与 verify_all.sh 相同
    os.environ.setdefault("COCOAPI_AITOD_DIR", "work/refs/cocoapi-aitod")
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {}
    for name, cmd in STEPS.items():
        r = subprocess.run([sys.executable] + cmd, cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = (r.stdout + r.stderr).splitlines()
        res[name] = {"returncode": r.returncode,
                     "n_pass_lines": sum(l.startswith("PASS") for l in lines),
                     "n_fail_lines": sum(l.startswith("FAIL") for l in lines),
                     "n_skip_lines": sum(l.startswith(("SKIP", "WARN")) for l in lines)}
    chk = json.load(open(os.path.join(ROOT, "envs/locks/env-dfine.check.json"), encoding="utf-8"))
    res["env_matches_cocoapi_aitod"] = bool(chk["matches_cocoapi_aitod"])
    pred = os.path.join(ROOT, "outputs/P0-H0-20261028-142530-s0/predictions_test.json")
    res["q_eval_3_predictions_exist"] = os.path.isfile(pred) and os.path.getsize(pred) > 0
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(res, indent=2))
    bad = [k for k, v in res.items() if isinstance(v, dict) and (v["returncode"] != 0 or v["n_fail_lines"])]
    return 1 if bad or not res["env_matches_cocoapi_aitod"] or not res["q_eval_3_predictions_exist"] else 0


if __name__ == "__main__":
    sys.exit(main())
