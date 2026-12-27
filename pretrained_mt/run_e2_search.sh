#!/usr/bin/env bash
# Tìm cấu hình E2 trên FLORES dev, rồi chấm test cho cấu hình được chọn. Chạy lại được: bỏ qua phần đã có.
cd "$(dirname "$0")" || exit 1
set -o pipefail
PY=.venv-btl/Scripts/python.exe
mkdir -p .cache
dev() {  # tên, rồi các tham số adapter
  local name=$1; shift; local files=()
  for d in en-vi vi-en; do
    local f=outputs/dev.$name.$d.jsonl; files+=("$f")
    [ -f "$f" ] || $PY translate.py --model gemmax2-2b "$@" --direction $d --test data/dev.flores.jsonl --batch-size 32 --output "$f" >.cache/dev.log 2>&1 || { tail -5 .cache/dev.log; exit 1; }
  done
  $PY evaluate.py "${files[@]}" --csv results/dev.csv 2>&1 | grep -E '^\{|Error'
  echo "$(date +%T) xong $name"
}
train() {  # tên, rồi các tham số train
  local name=$1; shift
  [ -f runs/$name/run.json ] || $PY finetune.py --out runs/$name --resume "$@" 2>&1 | grep -vE "Loading|[Ww]arn" || exit 1
}
dev base
dev e2-s050 --adapter runs/e2-mtet/best --adapter-scale 0.5
dev e2last-s025 --adapter runs/e2-mtet/last --adapter-scale 0.25
dev e2last-s050 --adapter runs/e2-mtet/last --adapter-scale 0.5
train e2-lr2e5 --train-pairs 10000 --lr 2e-5
dev lr2e5-last --adapter runs/e2-lr2e5/last
train e2-lr2e5-strict --train data/train.mtet.strict.jsonl --lr 2e-5
dev lr2e5-strict-last --adapter runs/e2-lr2e5-strict/last

H="--train data/train.human.jsonl --val data/val.human.jsonl --eval-pairs 200 --epochs 2 --eval-every 100"
train e2-human-lr2e5 $H --lr 2e-5
dev human-lr2e5-last --adapter runs/e2-human-lr2e5/last
dev human-lr2e5-best --adapter runs/e2-human-lr2e5/best
train e2-human-lr1e4 $H --lr 1e-4
dev human-lr1e4-best --adapter runs/e2-human-lr1e4/best
dev human-lr1e4-last --adapter runs/e2-human-lr1e4/last

# Được chọn theo COMET trung bình trên dev: human-lr1e4-best
for d in en-vi vi-en; do
  f=outputs/gemmax2-2b-e2-human.test.flores.$d.jsonl
  [ -f "$f" ] || $PY translate.py --model gemmax2-2b --adapter runs/e2-human-lr1e4/best --direction $d --test data/test.flores.jsonl --batch-size 32 --output "$f" >.cache/test.log 2>&1 || { tail -5 .cache/test.log; exit 1; }
done
$PY evaluate.py outputs/gemmax2-2b-e2-human.test.flores.{en-vi,vi-en}.jsonl 2>&1 | grep -E '^\{|Error'
