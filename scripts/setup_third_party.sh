#!/usr/bin/env bash
# 按 third_party/pins.tsv 把第三方仓库加为 git submodule 并锁定到指定提交。
# 第三方代码只读：本项目的修改全部放在 geophys/ 下，通过注册机制或启动器接入。
#
# 用法：
#   bash scripts/setup_third_party.sh            # 只拉取阶段 0~2 需要的仓库（Dome-DETR）
#   bash scripts/setup_third_party.sh all        # 拉取全部（阶段 4 跑对比基线前再用）
#   bash scripts/setup_third_party.sh refs       # 只拉取测试真值实现（cocoapi、cocoapi-aitod）到 work/refs/
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-core}"
git rev-parse --git-dir >/dev/null 2>&1 || git init -q

grep -v '^#' third_party/pins.tsv | while IFS=$'\t' read -r dir repo commit stack role; do
  [ -z "${dir}" ] && continue
  [ "$MODE" = "refs" ] && continue
  if [ "$MODE" != "all" ] && [ "$dir" != "Dome-DETR" ]; then continue; fi
  path="third_party/${dir}"
  if [ ! -d "$path/.git" ] && [ ! -f "$path/.git" ]; then
    git submodule add -q "https://github.com/${repo}.git" "$path"
  fi
  git -C "$path" fetch -q origin "$commit" || git -C "$path" fetch -q origin
  git -C "$path" checkout -q "$commit"
  echo "已锁定 ${dir} @ ${commit:0:7}  [${stack}] ${role}"
done

# 测试真值实现（克隆到 work/refs/，不作为 submodule）：bash scripts/setup_third_party.sh refs
if [ "$MODE" = "refs" ] || [ "$MODE" = "all" ]; then
  mkdir -p work/refs
  grep -v '^#' third_party/test_refs.tsv | while IFS=$'\t' read -r dir repo commit use; do
    [ -z "${dir}" ] && continue
    [ -d "work/refs/$dir/.git" ] || git clone -q "https://github.com/${repo}.git" "work/refs/$dir"
    git -C "work/refs/$dir" fetch -q origin "$commit" || true
    git -C "work/refs/$dir" checkout -q "$commit"
    echo "测试真值 ${dir} @ ${commit:0:7}：${use}"
  done
fi
