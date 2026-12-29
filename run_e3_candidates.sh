#!/usr/bin/env bash
# E3: GemmaX2 gốc dịch dữ liệu người dịch, 1 bản greedy + 3 bản sinh ngẫu nhiên. Chạy lại được.
cd "$(dirname "$0")" || exit 1
PY=.venv-btl/Scripts/python.exe
mkdir -p .cache
for split in val train; do
  for seed in 0 1 2 3; do  # 0 = greedy
    for d in en-vi vi-en; do
      f=outputs/e3/$split.s$seed.$d.jsonl
      [ -f "$f" ] && continue
      opt=(); [ $seed -gt 0 ] && opt=(--temperature 1.0 --top-p 0.9 --seed $seed)
      $PY translate.py --model gemmax2-2b --direction $d --test data/$split.human.jsonl --batch-size 32 \
        "${opt[@]}" --output "$f" >.cache/e3_gen.log 2>&1 || { tail -5 .cache/e3_gen.log; exit 1; }
      echo "$(date +%T) xong $f $(grep -E 'sentences_per_s|truncated|peak' "${f%.jsonl}.meta.json" | tr -d '\n')"
    done
  done
done
