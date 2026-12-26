"""Dịch FLORES bằng một hệ dịch rồi chấm spBLEU, chrF++ và (tùy chọn) COMET.

Ví dụ:
  python -m mt.evaluate --system ckpt:runs/vanilla --direction en-vi --comet
  python -m mt.evaluate --system envit5 --direction vi-en --comet
"""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

from . import flores, metrics, systems
from .data import DIRECTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", required=True, help="xem mt/systems.py")
    parser.add_argument("--direction", choices=sorted(DIRECTIONS), required=True)
    parser.add_argument("--split", choices=flores.SPLITS, default="devtest",
                        help="dev để chọn cấu hình, devtest để báo cáo")
    parser.add_argument("--data", type=Path, default=Path("data_mt"), help="nơi lưu FLORES")
    parser.add_argument("--comet", action="store_true", help="chấm thêm COMET (nên có GPU)")
    parser.add_argument("--limit", type=int, help="chỉ chấm N câu đầu, để chạy thử")
    parser.add_argument("--out", type=Path, help="mặc định reports/mt/<hệ>.<chiều>.<split>.json")
    parser.add_argument("--force", action="store_true", help="ghi đè tệp kết quả")
    args = parser.parse_args()

    label = re.sub(r"[^\w.-]+", "_", args.system).strip("_")
    out = args.out or Path("reports/mt") / f"{label}.{args.direction}.{args.split}.json"
    if out.exists() and not args.force:
        parser.error(f"{out} đã tồn tại. Thêm --force để ghi đè.")

    src_lang, tgt_lang = DIRECTIONS[args.direction]
    data = flores.load(args.split, args.data)
    sources, references = data[src_lang][:args.limit], data[tgt_lang][:args.limit]
    translate = systems.build(args.system)
    start = perf_counter()
    hypotheses = translate(sources, src_lang, tgt_lang)
    seconds = perf_counter() - start
    scores = metrics.score(hypotheses, references, sources, comet=args.comet)
    report = dict(system=args.system, direction=args.direction, split=args.split,
                  sentences=len(sources), translate_seconds=round(seconds, 1), scores=scores,
                  hypotheses=hypotheses)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "hypotheses"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
