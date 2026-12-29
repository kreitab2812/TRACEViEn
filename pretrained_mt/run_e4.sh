#!/usr/bin/env bash
# E4: đo tốc độ/VRAM của các loại attention, rồi kiểm tra chất lượng dịch có đổi không.
# Cần .venv-e4 (README, mục E4) và outputs/gemmax2-2b.test.flores.*.jsonl của E1 (eager). Đóng ứng dụng nặng trước khi đo.
cd "$(dirname "$0")" || exit 1
PY=.venv-e4/Scripts/python.exe
mkdir -p .cache
[ -f results/e4_bench.json ] || $PY -W ignore bench_attention.py --rounds 9 2>.cache/e4_bench.log || { tail -5 .cache/e4_bench.log; exit 1; }
for attn in sdpa fa4; do
  for d in en-vi vi-en; do
    f=outputs/gemmax2-2b-e4-$attn.test.flores.$d.jsonl
    [ -f "$f" ] || $PY -W ignore translate.py --model gemmax2-2b --attn $attn --direction $d --test data/test.flores.jsonl \
      --batch-size 32 --output "$f" >.cache/e4_test.log 2>&1 || { tail -5 .cache/e4_test.log; exit 1; }
    echo "$(date +%T) xong $f"
  done
done
$PY -W ignore compare.py gemmax2-2b gemmax2-2b-e4-sdpa gemmax2-2b-e4-fa4 --json results/e4_quality.json >.cache/e4_compare.log 2>&1 || tail -5 .cache/e4_compare.log
echo "$(date +%T) xong"
