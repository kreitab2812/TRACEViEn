#!/usr/bin/env bash
# E2c: train GemmaX2 trên đúng bộ dữ liệu trộn của E5 (MTet lọc chặt + người dịch), chấm mọi mốc trên FLORES dev.
cd "$(dirname "$0")" || exit 1
PY=.venv-btl/Scripts/python.exe
cat data/train.mtet.strict.jsonl data/train.human.jsonl > data/train.mix.jsonl
[ -f runs/e2-mix/run.json ] || $PY finetune.py --train data/train.mix.jsonl --val data/val.human.jsonl --eval-pairs 200 \
  --eval-every 530 --save-steps --out runs/e2-mix --resume 2>&1 | grep -E "^\{'step|Error|error"
files=()
for c in runs/e2-mix/step-*; do
  for d in en-vi vi-en; do
    f=outputs/dev.mix-${c##*/}.$d.jsonl; files+=("$f")
    [ -f "$f" ] || $PY translate.py --model gemmax2-2b --adapter $c --direction $d --test data/dev.flores.jsonl --batch-size 32 \
      --output "$f" >.cache/e2_mix.log 2>&1 || { tail -5 .cache/e2_mix.log; exit 1; }
  done
done
$PY evaluate.py "${files[@]}" --csv results/dev.csv 2>&1 | grep -E '^\{|Error'
echo "$(date +%T) xong E2c"
