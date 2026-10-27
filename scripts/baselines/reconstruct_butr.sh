#!/usr/bin/env bash
# 重建可运行的 BUTR（source_audit F2：仓库缺 src/data，无法导入）。
# 做法：把 third_party/BUTR 的锁定提交导出到 work/butr_rebuilt/（不改 third_party），
#       再用 third_party/Dome-DETR 锁定提交的 src/data 补上。生成 RECONSTRUCTED.json 记录来源与哈希。
# 所有用此目录得到的结果，在 claims 与论文中必须标注“BUTR（重建版）”。
# 参数兼容性未验证：重建后第一件事是用 BUTR 公开权重评测（registry.yaml 中的 checkpoint），
# 与 README 数字比较；差距超过 tol 时在 STATUS 记录，不得把重建版当作原版。
#
# 用法：bash scripts/baselines/reconstruct_butr.sh [BUTR目录] [Dome-DETR目录] [输出目录]
set -euo pipefail
cd "$(dirname "$0")/../.."
BUTR="${1:-third_party/BUTR}"
DOME="${2:-third_party/Dome-DETR}"
OUT="${3:-work/butr_rebuilt}"
pin() { awk -F'\t' -v n="$1" '$1==n{print $3}' third_party/pins.tsv; }
BC=$(pin BUTR); DC=$(pin Dome-DETR)
git -C "$BUTR" cat-file -e "$BC^{commit}" || { echo "FAIL BUTR 不在锁定提交 $BC"; exit 1; }
git -C "$DOME" cat-file -e "$DC^{commit}" || { echo "FAIL Dome-DETR 不在锁定提交 $DC"; exit 1; }
if git -C "$BUTR" cat-file -e "$BC:src/data" 2>/dev/null; then
  echo "FAIL BUTR@$BC 已含 src/data：F2 不再成立，不需要重建。请更新 source_audit 与 registry"; exit 1
fi
rm -rf "$OUT"; mkdir -p "$OUT"
git -C "$BUTR" archive "$BC" | tar -x -C "$OUT"
mkdir -p "$OUT/src/data"
git -C "$DOME" archive "$DC" src/data | tar -x -C "$OUT"
# 记录
python3 - "$OUT" "$BC" "$DC" <<'EOF'
import hashlib, json, os, sys
out, bc, dc = sys.argv[1:]
files = {}
for d, _, fs in os.walk(os.path.join(out, "src", "data")):
    for f in sorted(fs):
        p = os.path.join(d, f)
        files[os.path.relpath(p, out)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"butr_commit": bc, "dome_commit_for_src_data": dc, "overlay_files": files,
           "label": "BUTR（重建版）：src/data 来自 Dome-DETR，参数兼容性未验证"},
          open(os.path.join(out, "RECONSTRUCTED.json"), "w"), indent=2, ensure_ascii=False)
print(f"重建完成：{out}（覆盖 {len(files)} 个文件），记录在 {out}/RECONSTRUCTED.json")
EOF
# 静态检查：BUTR 配置里用到的组件名都能在 src/data 中找到定义
python3 - "$OUT" <<'EOF'
import os, re, sys
out = sys.argv[1]
src = "".join(open(os.path.join(d, f), encoding="utf-8", errors="ignore").read()
              for d, _, fs in os.walk(os.path.join(out, "src", "data")) for f in fs if f.endswith(".py"))
defined = set(re.findall(r"^class\s+(\w+)", src, re.M)) | set(re.findall(r"^def\s+(\w+)", src, re.M))
defined |= set(re.findall(r"^(\w+)\s*=\s*register\(", src, re.M))   # 形如 X = register()(T.X)
used = set()
for d, _, fs in os.walk(os.path.join(out, "configs")):
    for f in fs:
        if f.endswith(".yml"):
            used |= set(re.findall(r"type:\s*([A-Z]\w+)", open(os.path.join(d, f), encoding="utf-8").read()))
data_like = {u for u in used if re.search(r"Dataset|Loader|Collate|Evaluator|Transform|Resize|Flip|Crop|Photometric|Zoom|Sanitize|Convert|Normalize|Compose|Mosaic|Pad|Box", u)}
missing = sorted(u for u in data_like if u not in defined)
print("配置中用到的数据类组件：", len(data_like), "；在 src/data 中未找到定义：", missing or "无")
EOF
echo "下一步（env-dfine，GPU 服务器）：cd $OUT && 用 registry.yaml 中的公开权重评测，记录到 claims（标注重建版）"
