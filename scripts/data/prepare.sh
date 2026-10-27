#!/usr/bin/env bash
# 把 data/raw/ 下的原始下载整理成规范版本 data/coco/<数据集>/。只读 raw，不改 raw。
# 用法：bash scripts/data/prepare.sh <aitodv2|visdrone|sodad|tinyperson|sirst|nudt_sirst|irstd1k|all>
#
# 原始目录约定（下载后手工放置；位置写进 docs/data/DATA_PROTOCOL.md 第 2 节）：
#   raw/aitod/images/{trainval,test}/                   AI-TOD 官方工具 generate_aitod_imgs.py 的输出 images 目录
#   raw/aitodv2_ann/                                    AI-TOD-v2 标注下载；文件名用环境变量指定（来源未写明文件名）
#   raw/visdrone/VisDrone2019-DET-{train,val,test-dev}/{images,annotations}/
#   raw/sodad/{Images,Annotations}/
#   raw/tinyperson/tiny_set/                            TinyBenchmark 的目录（mini_annotations/、test/、erase_with_uncertain_dataset/）
#   raw/sirst/{images,masks,idx_427}/                   sirst 仓库 images.zip、masks.zip 解压 + idx_427/
#   raw/irstd_basic/<数据集名>/{images,masks,img_idx}/   BasicIRSTD 打包下载解压（NUDT-SIRST、IRSTD-1K）
# 每一步做完都会打印下一步应运行的核对命令。任何文件缺失都直接报错退出，不猜路径。
set -euo pipefail
cd "$(dirname "$0")/../.."
D="${GEOPHYS_DATA:-data}"
PY="${PYTHON:-$(command -v python >/dev/null && echo python || echo python3)}"
need() { for p in "$@"; do [ -e "$p" ] || { echo "FAIL 缺少：$p（见 docs/data/DATA_PROTOCOL.md 第 2 节）"; exit 1; }; done; }
lnr() { mkdir -p "$(dirname "$2")"; ln -sfnr "$1" "$2"; }

holdout() {   # D-AITOD-3：训练中的验证用留出集（frac 0.05，seed 0），不用 test
  local A="$D/coco/$1/annotations"
  "$PY" scripts/data/make_holdout.py --ann "$A/trainval.json" --frac "${HOLDOUT_FRAC:-0.05}" --seed 0 \
      --out-train "$A/train_sub.json" --out-holdout "$A/holdout.json"
}

aitodv2() {
  : "${AITODV2_TRAINVAL_JSON:?请设置 AITODV2_TRAINVAL_JSON=下载的 v2 trainval 标注路径（如 $D/raw/aitodv2_ann/small_trainval_v2_2.0.json）}"
  : "${AITODV2_TEST_JSON:?请设置 AITODV2_TEST_JSON=下载的 v2 test 标注路径}"
  need "$D/raw/aitod/images/trainval" "$D/raw/aitod/images/test" "$AITODV2_TRAINVAL_JSON" "$AITODV2_TEST_JSON"
  lnr "$D/raw/aitod/images/trainval" "$D/coco/aitodv2/images/trainval"
  lnr "$D/raw/aitod/images/test"     "$D/coco/aitodv2/images/test"
  lnr "$AITODV2_TRAINVAL_JSON" "$D/coco/aitodv2/annotations/trainval.json"
  lnr "$AITODV2_TEST_JSON"     "$D/coco/aitodv2/annotations/test.json"
  holdout aitodv2
}

visdrone() {
  local R="$D/raw/visdrone" O="$D/coco/visdrone/annotations" W="$D/work/visdrone"
  need "$R/VisDrone2019-DET-train" "$R/VisDrone2019-DET-val" "$R/VisDrone2019-DET-test-dev"
  mkdir -p "$O" "$W"
  # D-VIS-1：dome 协议（保留类别 0 忽略区域，iscrowd=1）为规范标注，统一评测在其上做忽略区域过滤；
  #          clean 协议（丢弃忽略区域）另存为 *_clean.json，供 BUTR 等基线训练/复现
  for proto in dome clean; do
    for sp in train val test-dev; do
      "$PY" scripts/data/visdrone_to_coco.py --split-dir "$R/VisDrone2019-DET-$sp" --protocol $proto --out "$W/${sp}_$proto.json"
    done
    suf=$([ $proto = dome ] && echo "" || echo "_$proto")
    "$PY" scripts/data/merge_coco.py --inputs "$W/train_$proto.json" "$W/val_$proto.json" --out "$O/trainval$suf.json"
    cp "$W/test-dev_$proto.json" "$O/test$suf.json"
  done
  "$PY" scripts/data/link_images.py --srcs "$R/VisDrone2019-DET-train/images" "$R/VisDrone2019-DET-val/images" \
      --dst "$D/coco/visdrone/images/trainval"
  lnr "$R/VisDrone2019-DET-test-dev/images" "$D/coco/visdrone/images/test"
  holdout visdrone
}

sodad() {
  need "$D/raw/sodad/Images" "$D/raw/sodad/Annotations"
  "$PY" scripts/data/make_sodad_split_configs.py --raw "$D/raw/sodad" --out-dir "$D/work/sodad" ${SODAD_PER_SPLIT:+--img-subdir-per-split}
  echo "下一步（env-mmdet2 中，CFINet 的切图脚本）："
  for sp in train val test; do
    echo "  python third_party/CFINet/tools/img_split/sodad_split.py --cfgJson $D/work/sodad/configs/split_$sp.json"
  done
}

tinyperson() {
  local T="$D/raw/tinyperson/tiny_set"
  need "$T/mini_annotations/tiny_set_train_sw640_sh512_all_erase.json" "$T/mini_annotations/tiny_set_test_all.json" \
       "$T/erase_with_uncertain_dataset/train" "$T/test"
  echo "TinyPerson 直接使用 TinyBenchmark 布局，无需转换"
}

sirst() {
  local R="$D/raw/sirst" O="$D/coco/sirst/annotations"
  need "$R/images" "$R/masks" "$R/idx_427/trainval.txt" "$R/idx_427/test.txt"
  mkdir -p "$O"
  for sp in trainval test; do   # D-IR-4：Misc_111 掩膜尺寸不一致，显式允许缩放并记录
    "$PY" scripts/data/irstd_to_coco.py --root "$R" --mask-suffix _pixels0 --split-file idx_427/$sp.txt \
        --name sirst --resize-mismatched --out "$O/$sp.json"
  done
}

irstd_basic() {   # $1 = 规范名，$2 = BasicIRSTD 包内的目录名
  local R="$D/raw/irstd_basic/$2" O="$D/coco/$1/annotations"
  need "$R/images" "$R/masks" "$R/img_idx/train_$2.txt" "$R/img_idx/test_$2.txt"
  mkdir -p "$O"
  "$PY" scripts/data/irstd_to_coco.py --root "$R" --split-file "img_idx/train_$2.txt" --name "$1" --out "$O/trainval.json"
  "$PY" scripts/data/irstd_to_coco.py --root "$R" --split-file "img_idx/test_$2.txt"  --name "$1" --out "$O/test.json"
}

case "${1:-}" in
  aitodv2) aitodv2 ;;
  visdrone) visdrone ;;
  sodad) sodad ;;
  tinyperson) tinyperson ;;
  sirst) sirst ;;
  nudt_sirst) irstd_basic nudt_sirst NUDT-SIRST ;;
  irstd1k) irstd_basic irstd1k IRSTD-1K ;;
  all) for x in aitodv2 visdrone sodad tinyperson sirst nudt_sirst irstd1k; do bash "$0" "$x" || echo "WARN $x 未完成"; done; exit 0 ;;
  *) echo "用法：$0 <aitodv2|visdrone|sodad|tinyperson|sirst|nudt_sirst|irstd1k|all>"; exit 2 ;;
esac
echo "完成 $1。下一步：python scripts/verify_data.py --only $1 → 人工核对 → --freeze → python scripts/data/make_views.py"
