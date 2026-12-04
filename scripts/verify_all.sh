#!/usr/bin/env bash
# 一键核对。每个阶段开始前、每次提交前、每次写结论前都运行。任何一项失败，都不得继续。
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$(command -v python >/dev/null && echo python || echo python3)}"
status=0
# 测试真值与第三方原脚本的默认位置（可用环境变量覆盖）
export COCOAPI_DIR="${COCOAPI_DIR:-work/refs/cocoapi}"
export COCOAPI_AITOD_DIR="${COCOAPI_AITOD_DIR:-work/refs/cocoapi-aitod}"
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
step "7. 数据转换脚本（含与官方脚本比对）"    "$PY" tests/test_data.py
step "8. 统一评测器（与官方 cocoeval 逐元素比对）" "$PY" tests/test_eval.py
step "9. 启动器与命令生成器"                  "$PY" tests/test_launch.py
step "10. 基线登记表（配置存在、公开数字逐行核对）" "$PY" scripts/verify_baselines.py
step "11. 基线数据视图（链接不悬空）"          "$PY" scripts/data/make_views.py --check --present-only
step "12. 实验脚本冒烟测试"                    "$PY" tests/test_experiments.py
step "13. Dome-DETR 适配器（NWD 匹配器真实运行）" "$PY" tests/test_adapters.py
step "14. P1 标定脚本（边误差配对与拟合）" "$PY" tests/test_pre0.py
step "15. H12 精修头（窗口几何、三个臂、Dome EMA 骨干一致性）" "$PY" tests/test_h12.py
step "16. H12 ctrl（每 epoch 存档适配层、选模规则）" "$PY" tests/test_h12_ctrl.py
step "17. H14 量化探针与解码（取整、期望命中解码、gt 上限、取整准确率）" "$PY" tests/test_quant_snap.py
step "18. H14 lattice_export 适配层（格概率、与 Dome 解码一致、未设环境变量时不变）" "$PY" tests/test_lattice_export.py
step "19. P3-3 中心热图分支与门统计" "$PY" tests/test_p3_gate.py
step "20. 交互份额打乱对照" "$PY" tests/test_shuffle_null.py

echo
if [ $status -ne 0 ]; then
  echo "存在失败项：先修复，不得继续写结论或进入下一阶段"
elif [ $skips -ne 0 ]; then
  echo "没有失败项，但存在 SKIP/WARN：被跳过的部分（未拉取的仓库、未下载的数据、未安装的 PyTorch）尚未核对，不能视为已验证"
else
  echo "全部通过"
fi
exit $status
