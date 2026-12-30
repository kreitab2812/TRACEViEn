"""So từng cặp hệ thống trên FLORES test: hiệu điểm, khoảng tin cậy 95% (bootstrap theo câu) và tỉ lệ thắng.

Ví dụ (tên = phần trước .test.flores.<chiều>.jsonl trong outputs/):
  python compare.py gemmax2-2b gemmax2-2b-e3-cpo --json results/so_sanh.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DIRECTIONS, ROOT, read_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("systems", nargs="+")
    p.add_argument("--json", type=Path)
    p.add_argument("--samples", type=int, default=2000)
    args = p.parse_args()

    import torch
    from comet import load_from_checkpoint
    from sacrebleu.metrics import BLEU, CHRF

    from evaluate import COMET_CKPT
    from metricx import MetricX

    data = {(s, d): read_jsonl(ROOT / "outputs" / f"{s}.test.flores.{d}.jsonl")
            for s in args.systems for d in DIRECTIONS}
    for d in DIRECTIONS:
        assert len({tuple(r["id"] for r in data[s, d]) for s in args.systems}) == 1
    comet = load_from_checkpoint(str(COMET_CKPT))
    seg = {k: {"COMET": np.array(comet.predict(
        [{"src": r["src"], "mt": r["hyp"], "ref": r["ref"]} for r in rows], batch_size=32, gpus=1,
        num_workers=0, progress_bar=False).scores) * 100} for k, rows in data.items()}
    del comet
    torch.cuda.empty_cache()
    metricx = MetricX()
    for k, rows in data.items():
        seg[k]["MetricX"] = np.array(metricx.score([{x: r[x] for x in ("src", "hyp", "ref")} for r in rows]))

    surface = {"spBLEU": BLEU(tokenize="flores200"), "chrF++": CHRF(word_order=2)}
    result = {}
    for d in DIRECTIONS:
        n = len(data[args.systems[0], d])
        picks = np.random.default_rng(0).integers(0, n, (args.samples, n))
        stats = {(s, m): np.array(metric._extract_corpus_statistics(
            [r["hyp"] for r in data[s, d]], [[r["ref"] for r in data[s, d]]]))
            for s in args.systems for m, metric in surface.items()}

        def values(s, m):
            """Điểm trên toàn bộ tập và trên từng mẫu bootstrap (cùng mẫu cho mọi hệ thống)."""
            if m in surface:
                def f(idx):
                    return surface[m]._compute_score_from_stats(list(stats[s, m][idx].sum(0))).score
                return f(np.arange(n)), np.array([f(i) for i in picks])
            return seg[s, d][m].mean(), seg[s, d][m][picks].mean(1)

        boot = {(s, m): values(s, m) for s in args.systems for m in ("spBLEU", "chrF++", "COMET", "MetricX")}
        out = result[d] = {"diem": {s: {m: round(float(boot[s, m][0]), 3) for m in ("spBLEU", "chrF++", "COMET", "MetricX")}
                                    for s in args.systems}, "hieu": {}}
        for i, a in enumerate(args.systems):
            for b in args.systems[i + 1 :]:
                row = out["hieu"][f"{b} - {a}"] = {}
                for m in ("spBLEU", "chrF++", "COMET", "MetricX"):
                    lo, hi = np.percentile(boot[b, m][1] - boot[a, m][1], [2.5, 97.5])
                    row[m] = {"hieu": round(float(boot[b, m][0] - boot[a, m][0]), 3),
                              "ktc95": [round(float(lo), 3), round(float(hi), 3)]}
                for m, sign in (("COMET", 1), ("MetricX", -1)):
                    diff = sign * (seg[b, d][m] - seg[a, d][m])
                    row[m]["thang_thua_hoa"] = [int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum())]
        print(d, json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
