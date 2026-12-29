"""Chấm spBLEU, chrF++ và COMET cho một hoặc nhiều file đầu ra của translate.py.

Ví dụ:
  python evaluate.py outputs/*.jsonl
  python evaluate.py outputs/a.jsonl --no-comet
"""
import argparse
import csv
import glob
import json
from pathlib import Path

from common import ROOT, read_jsonl

COMET_CKPT = ROOT / "models" / "wmt22-comet-da" / "checkpoints" / "model.ckpt"


def surface_scores(rows):
    from sacrebleu.metrics import BLEU, CHRF

    hyps, refs = [r["hyp"] for r in rows], [[r["ref"] for r in rows]]
    # Cùng cấu hình với mt/metrics.py ở nhánh Hien-branch để điểm của cả nhóm so được với nhau.
    bleu = BLEU(tokenize="flores200")  # spBLEU
    chrf = CHRF(word_order=2)  # chrF++
    result = {"spBLEU": bleu.corpus_score(hyps, refs).score,
              "chrF++": chrf.corpus_score(hyps, refs).score}
    return result, {"spBLEU": str(bleu.get_signature()), "chrF++": str(chrf.get_signature())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--no-comet", action="store_true")
    p.add_argument("--comet-batch-size", type=int, default=16)
    p.add_argument("--cpu", action="store_true", help="chạy COMET trên CPU")
    p.add_argument("--csv", type=Path, default=ROOT / "results" / "metrics.csv")
    args = p.parse_args()

    files = [Path(f) for pat in args.files for f in (sorted(glob.glob(pat)) or [pat])]
    comet = None
    if not args.no_comet:
        import torch
        from comet import load_from_checkpoint

        torch.set_float32_matmul_precision("high")
        comet = load_from_checkpoint(str(COMET_CKPT))
        gpus = 0 if args.cpu or not torch.cuda.is_available() else 1

    # Giữ kết quả cũ trong CSV, chỉ thay dòng của file được chấm lại.
    table = {}
    if args.csv.exists():
        with open(args.csv, encoding="utf-8-sig", newline="") as f:
            table = {r["file"]: r for r in csv.DictReader(f)}

    signature = {}
    for path in files:
        rows = read_jsonl(path)
        directions = {r["direction"] for r in rows}
        if len(directions) != 1:
            raise SystemExit(f"{path}: phải có đúng một chiều dịch, đang có {directions}")
        scores, signature = surface_scores(rows)
        if comet:
            data = [{"src": r["src"], "mt": r["hyp"], "ref": r["ref"]} for r in rows]
            out = comet.predict(data, batch_size=args.comet_batch_size, gpus=gpus,
                                num_workers=0, progress_bar=False)
            scores["COMET"] = out.system_score * 100
        row = {
            "file": path.name, "direction": directions.pop(), "n": len(rows),
            **{k: f"{scores[k]:.2f}" if k in scores else "" for k in ("spBLEU", "chrF++", "COMET")},
            "empty": sum(not r["hyp"] for r in rows),
            "truncated": sum(r.get("truncated", False) for r in rows),
        }
        table[path.name] = row
        print(json.dumps(row, ensure_ascii=False))

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, extrasaction="ignore",
                           fieldnames=["file", "direction", "n", "spBLEU", "chrF++", "COMET", "empty", "truncated"])
        w.writeheader()
        w.writerows(table.values())
    print("Cấu hình metric:", signature, "| COMET: wmt22-comet-da (x100)" if comet else "")
    print("->", args.csv)


if __name__ == "__main__":
    main()
