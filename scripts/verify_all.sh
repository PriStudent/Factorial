#!/usr/bin/env bash
# 一键核对。每个阶段开始前、每次提交前、每次写结论前都运行。任何一项失败，都不得继续。
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$(command -v python >/dev/null && echo python || echo python3)}"
status=0
skips=0
step() {
  echo; echo "==== $1 ===="; shift
  out="$("$@" 2>&1)"; rc=$?
  echo "$out"
  [ $rc -ne 0 ] && status=1
  echo "$out" | grep -qE "^(SKIP|WARN)" && skips=1
  return 0
}

step "1. 单元测试（NumPy 参考实现）"        "$PY" tests/test_core_np.py
step "2. PyTorch 与 NumPy 一致性"            "$PY" tests/test_torch_parity.py
step "3. 第三方提取清单（文件/锚点/行号）"    "$PY" scripts/verify_manifest.py
step "4. 第三方仓库未被改动且在锁定提交"      "$PY" scripts/verify_third_party.py
step "5. 数据（存在性/公开数字/锁文件）"      "$PY" scripts/verify_data.py
step "6. 论断台账（每个数字都有证据）"        "$PY" scripts/check_claims.py

echo
if [ $status -ne 0 ]; then
  echo "存在失败项：先修复，不得继续写结论或进入下一阶段"
elif [ $skips -ne 0 ]; then
  echo "没有失败项，但存在 SKIP/WARN：被跳过的部分（未拉取的仓库、未下载的数据、未安装的 PyTorch）尚未核对，不能视为已验证"
else
  echo "全部通过"
fi
exit $status
