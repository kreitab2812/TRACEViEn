#!/usr/bin/env bash
# E3: train CPO và SFT trên cùng dữ liệu cặp, chấm mọi mốc trên FLORES dev. Chạy lại được: bỏ qua phần đã có.
# Cần có trước: run_e3_candidates.sh rồi prepare_cpo.py
cd "$(dirname "$0")" || exit 1
set -o pipefail
PY=.venv-btl/Scripts/python.exe
mkdir -p .cache
train() {  # tên, rồi các tham số train
  local name=$1; shift
  [ -f runs/$name/run.json ] || $PY finetune.py --cpo --out runs/$name --resume --save-steps \
    --eval-pairs 200 --eval-every 100 "$@" 2>&1 | grep -E "^\{'step|Error|error|loss" || exit 1
  echo "$(date +%T) train xong $name"
}
dev() {  # tên lần train
  local name=$1 files=()
  for ckpt in runs/$name/step-*; do
    for d in en-vi vi-en; do
      local f=outputs/dev.$name.${ckpt##*/}.$d.jsonl; files+=("$f")
      [ -f "$f" ] || $PY translate.py --model gemmax2-2b --adapter $ckpt --direction $d --test data/dev.flores.jsonl \
        --batch-size 32 --output "$f" >.cache/e3_dev.log 2>&1 || { tail -5 .cache/e3_dev.log; exit 1; }
    done
  done
  $PY evaluate.py "${files[@]}" --csv results/dev.csv 2>&1 | grep -E '^\{|Error'
  echo "$(date +%T) dev xong $name"
}
train e3-cpo-lr1e4 --lr 1e-4 && dev e3-cpo-lr1e4
train e3-sft-chosen --lr 1e-4 --pref-weight 0 && dev e3-sft-chosen
train e3-cpo-lr2e5 --lr 2e-5 && dev e3-cpo-lr2e5

# Được chọn theo COMET trung bình trên dev, mỗi phương pháp một mốc: đều là step-200 của lr 1e-4
test_set() {  # tên đầu ra, adapter
  for d in en-vi vi-en; do
    local f=outputs/gemmax2-2b-$1.test.flores.$d.jsonl
    [ -f "$f" ] || $PY translate.py --model gemmax2-2b --adapter $2 --direction $d --test data/test.flores.jsonl \
      --batch-size 32 --output "$f" >.cache/e3_test.log 2>&1 || { tail -5 .cache/e3_test.log; exit 1; }
  done
}
test_set e3-cpo runs/e3-cpo-lr1e4/step-200
test_set e3-sft-chosen runs/e3-sft-chosen/step-200
$PY evaluate.py outputs/gemmax2-2b-e3-{cpo,sft-chosen}.test.flores.{en-vi,vi-en}.jsonl 2>&1 | grep -E '^\{|Error'
$PY compare.py gemmax2-2b gemmax2-2b-e2-human gemmax2-2b-e3-sft-chosen gemmax2-2b-e3-cpo --json results/e3_compare.json
