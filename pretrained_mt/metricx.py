"""Chấm bản dịch bằng MetricX-24 (điểm lỗi 0-25, THẤP là tốt). Độc lập với COMET.

E3 dùng chế độ không tham chiếu để chọn cặp; khi đánh giá thì thêm --with-ref:
  python metricx.py outputs/a.jsonl outputs/b.jsonl --with-ref
"""
import argparse
import csv
from pathlib import Path

from common import ROOT, read_jsonl

CKPT = ROOT / "models" / "metricx-24-large"
TOKENIZER = ROOT / "models" / "mt5-large-tokenizer"
SCORE_TOKEN = 250089  # <extra_id_10>: logit của token này chính là điểm


class MetricX:
    def __init__(self, device="cuda"):
        import torch
        from sentencepiece import SentencePieceProcessor
        from transformers import MT5ForConditionalGeneration

        self.device = device
        # Nạp từ bytes: bản C++ không mở được đường dẫn có dấu tiếng Việt trên Windows.
        self.tok = SentencePieceProcessor(model_proto=(TOKENIZER / "spiece.model").read_bytes())
        # Lớp hồi quy của Google có cùng trọng số với mT5 gốc, chỉ đọc một logit ở bước giải mã đầu tiên.
        self.model = MT5ForConditionalGeneration.from_pretrained(CKPT, dtype=torch.float32).to(device).eval()

    def score(self, rows, budget=6000):
        """rows: dict có src, hyp và (tùy chọn) ref. Mỗi batch tối đa `budget` token kể cả đệm."""
        import torch

        texts = [f"source: {r['src']} candidate: {r['hyp']}" + (f" reference: {r['ref']}" if "ref" in r else "")
                 for r in rows]
        ids = [self.tok.encode(t)[:1535] for t in texts]  # không có EOS, như bản gốc
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        out, s = [0.0] * len(ids), 0
        while s < len(order):
            width = len(ids[order[s]])
            idx = order[s : s + max(1, min(128, budget // width))]
            s += len(idx)
            x = torch.zeros((len(idx), width), dtype=torch.long)
            mask = torch.zeros_like(x)
            for k, i in enumerate(idx):
                x[k, : len(ids[i])] = torch.tensor(ids[i])
                mask[k, : len(ids[i])] = 1
            with torch.inference_mode():
                logits = self.model(input_ids=x.to(self.device), attention_mask=mask.to(self.device),
                                    decoder_input_ids=torch.zeros((len(idx), 1), dtype=torch.long, device=self.device),
                                    use_cache=False).logits
            for i, v in zip(idx, logits[:, 0, SCORE_TOKEN].clamp(0, 25).tolist()):
                out[i] = v
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--with-ref", action="store_true")
    p.add_argument("--csv", type=Path, default=ROOT / "results" / "metricx.csv")
    args = p.parse_args()
    table = {}
    if args.csv.exists():
        with open(args.csv, encoding="utf-8-sig", newline="") as f:
            table = {(r["file"], r["mode"]): r for r in csv.DictReader(f)}
    metric, mode = MetricX(), "ref" if args.with_ref else "qe"
    for path in args.files:
        rows = [{k: r[k] for k in (("src", "hyp", "ref") if args.with_ref else ("src", "hyp"))}
                for r in read_jsonl(path)]
        s = metric.score(rows)
        table[path.name, mode] = {"file": path.name, "mode": mode, "n": len(s), "MetricX": f"{sum(s) / len(s):.3f}"}
        print(table[path.name, mode], flush=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "mode", "n", "MetricX"])
        w.writeheader()
        w.writerows(table.values())


if __name__ == "__main__":
    main()
