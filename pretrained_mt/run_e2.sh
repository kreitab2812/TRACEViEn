#!/usr/bin/env bash
# E2: train (chạy tiếp được) -> dịch FLORES hai chiều -> chấm điểm. Chờ đến khi GPU trống.
cd "$(dirname "$0")" || exit 1
set -o pipefail
PY=.venv-btl/Scripts/python.exe; OUT=runs/e2-mtet; ok=0
echo "$(date +%T) cho GPU trong >= 7200 MiB"
while [ $ok -lt 3 ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
  if [ "$free" -ge 7200 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 10
done
echo "$(date +%T) TRAIN"
if [ ! -f $OUT/run.json ]; then $PY finetune.py --out $OUT --resume 2>&1 | grep -vE "Loading|warn" || exit 1; fi
for d in en-vi vi-en; do
  f=outputs/gemmax2-2b-e2-mtet.test.flores.$d.jsonl
  [ -f "$f" ] || $PY translate.py --model gemmax2-2b --adapter $OUT/best --direction $d --test data/test.flores.jsonl --batch-size 32 --output "$f" 2>&1 | tr '\r' '\n' | grep -E 'Error|"seconds|"empty|"trunc|vram' || exit 1
done
$PY evaluate.py outputs/gemmax2-2b-e2-mtet.test.flores.{en-vi,vi-en}.jsonl 2>&1 | grep -E '^\{|Error|->'
