"""E3: chấm các ứng viên bằng MetricX-24 (không tham chiếu) rồi tạo cặp chosen/rejected cho CPO.

Ứng viên của mỗi câu: bản dịch người + 1 bản greedy + 3 bản sinh ngẫu nhiên của GemmaX2 (run_e3_candidates.sh).
Không dùng đầu ra của Hunyuan-MT: licence cấm dùng nó để cải thiện model khác.
"""
import argparse
import hashlib
import json
from collections import Counter

from common import DATA, DIRECTIONS, ROOT, read_jsonl, write_jsonl

OUT = ROOT / "outputs" / "e3"
NAMES = ("greedy", "s1", "s2", "s3")


def candidates(split):
    rows = []
    for d in DIRECTIONS:
        files = [read_jsonl(OUT / f"{split}.s{k}.{d}.jsonl") for k in range(len(NAMES))]
        for same in zip(*files, strict=True):
            first = same[0]
            assert len({r["id"] for r in same}) == 1
            found = {" ".join(first["ref"].split()): "human"}  # trùng bản dịch thì giữ một
            for name, r in zip(NAMES, same):
                if r["hyp"] and not r["truncated"]:
                    found.setdefault(r["hyp"], name)
            rows += [{"id": first["id"], "direction": d, "src": first["src"], "hyp": h, "from": n}
                     for h, n in found.items()]
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-gap", type=float, default=0.5, help="chênh điểm tối thiểu giữa chosen và rejected")
    p.add_argument("--reuse-scores", action="store_true", help="dùng lại điểm trong outputs/e3/*.scored.jsonl")
    args = p.parse_args()
    metric, stats = None, {"min_gap": args.min_gap}
    for split in ("val", "train"):
        scored = OUT / f"{split}.scored.jsonl"
        rows = candidates(split)
        if args.reuse_scores:
            old = {(r["id"], r["direction"], r["hyp"]): r["score"] for r in read_jsonl(scored)}
            scores = [old[r["id"], r["direction"], r["hyp"]] for r in rows]
        else:
            if metric is None:
                from metricx import MetricX
                metric = MetricX()
            scores = metric.score([{"src": r["src"], "hyp": r["hyp"]} for r in rows])
        for r, s in zip(rows, scores, strict=True):
            r["score"] = s
        write_jsonl(scored, rows)
        groups = {}
        for r in rows:
            groups.setdefault((r["id"], r["direction"]), []).append(r)
        pairs, count = [], Counter()
        for (i, d), group in groups.items():
            good, bad = min(group, key=lambda r: r["score"]), max(group, key=lambda r: r["score"])
            if bad["score"] - good["score"] < args.min_gap:
                count["bo:chenh_nho"] += 1
                continue
            count[f"chosen:{good['from']}"] += 1
            count[f"rejected:{bad['from']}"] += 1
            count[f"giu:{d}"] += 1
            pairs.append({"id": i, "direction": d, "src": good["src"], "chosen": good["hyp"], "rejected": bad["hyp"],
                          "chosen_score": good["score"], "rejected_score": bad["score"]})
        path = DATA / f"{split}.cpo.jsonl"
        write_jsonl(path, pairs)
        by = {}
        for r in rows:
            by.setdefault(r["from"], []).append(r["score"])
        stats[split] = {"cau_nguon": len(groups), "cap": len(pairs), **dict(sorted(count.items())),
                        "diem_trung_binh": {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())},
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (DATA / "stats.cpo.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
