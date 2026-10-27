#!/usr/bin/env bash
# 一键核对。每个阶段开始前、每次提交前、每次写结论前都运行。任何一项失败，都不得继续。
set -uo pipefail
cd "$(dirname "$0")/.."
status=0
step() { echo; echo "==== $1 ===="; shift; "$@" || status=1; }

step "1. 单元测试（NumPy 参考实现）"        python tests/test_core_np.py
step "2. PyTorch 与 NumPy 一致性"            python tests/test_torch_parity.py
step "3. 第三方提取清单（文件/锚点/行号）"    python scripts/verify_manifest.py
step "4. 第三方仓库未被改动且在锁定提交"      python scripts/verify_third_party.py
step "5. 数据（存在性/公开数字/锁文件）"      python scripts/verify_data.py
step "6. 论断台账（每个数字都有证据）"        python scripts/check_claims.py

echo
[ $status -eq 0 ] && echo "全部通过" || echo "存在失败项：先修复，不得继续写结论或进入下一阶段"
exit $status
