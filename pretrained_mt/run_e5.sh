#!/usr/bin/env bash
# E5: fine-tune model diffusion và model AR gốc của nó trên cùng dữ liệu, chọn mốc trên dev. Chạy lại được.
# Cần .venv-e4 (có einops), hai model trong models/, dữ liệu của prepare_mtet.py và prepare_human.py.
cd "$(dirname "$0")" || exit 1
PY=.venv-e4/Scripts/python.exe
mkdir -p .cache
gen() {  # tên file ra (không có chiều), file test, rồi các tham số của e5.py
  local name=$1 test=$2; shift 2
  for d in en-vi vi-en; do
    local f=outputs/$name.$d.jsonl
    [ -f "$f" ] || $PY -W ignore e5.py --direction $d --test $test --output $f "$@" >.cache/e5_gen.log 2>&1 || { tail -5 .cache/e5_gen.log; exit 1; }
  done
  echo "$(date +%T) xong $name"
}
DEV="data/dev.flores.jsonl --limit 200"
for k in diffusion ar; do
  [ -f runs/e5-$k/run.json ] || { rm -rf runs/e5-$k; $PY -W ignore e5_train.py --kind $k --out runs/e5-$k 2>.cache/e5_train.log | grep "^{'step" || { tail -5 .cache/e5_train.log; exit 1; }; }
  gen e5dev.$k-goc $DEV --kind $k
  for c in runs/e5-$k/step-*; do gen e5dev.$k-${c##*/} $DEV --kind $k --adapter $c; done
done
[ -f results/e5_dev.csv ] || $PY -W ignore evaluate.py outputs/e5dev.*.jsonl --csv results/e5_dev.csv 2>/dev/null | grep '^{'

# Chọn theo COMET trung bình hai chiều trên dev
AR=runs/e5-ar/step-1056
DIF=runs/e5-diffusion/step-1584
# Đánh đổi số bước và chất lượng
for t in 0.7 0.5 0.3 0.0; do gen e5thr.$t $DEV --kind diffusion --adapter $DIF --threshold $t; done
$PY -W ignore evaluate.py outputs/e5thr.*.jsonl --csv results/e5_dev.csv 2>/dev/null | grep '^{'
TEST=data/test.flores.jsonl
gen e5-ar.test.flores $TEST --kind ar --adapter $AR --batch-size 32
gen e5-diffusion.test.flores $TEST --kind diffusion --adapter $DIF
gen e5-diffusion-t05.test.flores $TEST --kind diffusion --adapter $DIF --threshold 0.5
[ -f results/e5_bench.json ] || $PY -W ignore e5_bench.py --ar $AR --diffusion $DIF 2>.cache/e5_bench.log
[ -f results/e5_compare.json ] || $PY -W ignore compare.py e5-ar e5-diffusion e5-diffusion-t05 --json results/e5_compare.json >.cache/e5_compare.log 2>&1 || tail -5 .cache/e5_compare.log
echo "$(date +%T) xong E5"
