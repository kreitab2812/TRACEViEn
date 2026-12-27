"""Tạo tập train/val cho E2 từ MTet (một shard), lọc theo luật rồi lọc cặp lệch nghĩa.

Bước lọc lệch nghĩa dùng NLL của GemmaX2 gốc cho câu Việt khi biết câu Anh: cặp không
phải bản dịch của nhau có NLL cao bất thường. Nhược điểm: cũng bỏ bớt cặp đúng nhưng khó.

  python prepare_mtet.py            # cần GPU cho bước lọc lệch nghĩa
"""
import argparse
import json
import random
import re
from collections import Counter

import pyarrow.parquet as pq

from common import DATA, read_jsonl, write_jsonl
from download_data import sha256
from prepare_data import NUM, clean, key, keys_of, read_flores, read_opus, reject_reason

STRICT = 10000
MONTH = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.I)


def tidy(s):
    """MTet chèn khoảng trắng phía trong ngoặc kép: '" Xin chào. "' -> '"Xin chào."'."""
    s = clean(s)
    return re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', s)


def detok(s):
    """Bỏ khoảng trắng thừa trước dấu câu và trong ngoặc: '(WNGD ),' -> '(WNGD),'."""
    return re.sub(r"([(\[])\s+", r"\1", re.sub(r"\s+([,.;:?!)\]])", r"\1", s))


def parse(row):
    source, target = row["translation"]["source"], row["translation"]["target"]
    head = row["prompt"].replace(source, " ").lower()
    to_vi = "vietnamese" in head or "tiếng việt" in head
    to_en = "english" in head or "tiếng anh" in head
    if to_vi == to_en:
        return None
    return (tidy(source), tidy(target)) if to_vi else (tidy(target), tidy(source))


def numbers_ok(en, vi):
    """Mọi số bên Anh phải có bên Việt; bên Việt chỉ được dư khi có tên tháng (December -> 12)."""
    a, b = Counter(NUM.findall(en)), Counter(NUM.findall(vi))
    norm = lambda c: Counter({k.lstrip("0") or "0": v for k, v in c.items()})
    a, b = norm(a), norm(b)
    return not (a - b) and (not (b - a) or bool(MONTH.search(en)))


def reason(en, vi, args):
    # Bỏ chữ số trước khi gọi bộ lọc chung, vì luật số ở đó loại nhầm mọi câu có tên tháng.
    why = reject_reason(NUM.sub("0", en), NUM.sub("0", vi), args.min_words, args.max_words)
    if why == "lech_so":
        why = None
    if why:
        return why
    if not numbers_ok(en, vi):
        return "lech_so"
    if en.count('"') % 2 or vi.count('"') % 2:
        return "ngoac_le"
    if en[0].isupper() != vi[0].isupper():
        return "lech_hoa_dau"
    if (en[-1] in ".?!") != (vi[-1] in ".?!"):
        return "lech_dau_cuoi"
    return None


def select(rows, args, blocked, limit, stats):
    seen, out = set(), []
    for row in rows:
        pair = parse(row)
        why = "khong_ro_chieu" if pair is None else reason(*pair, args)
        if why is None:
            keys = {"en:" + key(pair[0]), "vi:" + key(pair[1])}
            why = "trung_test" if keys & blocked else "trung_lap" if keys & seen else None
        stats[why or "giu_lai"] += 1
        if why is None:
            seen |= keys
            out.append(pair)
            if len(out) >= limit:
                break
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-pairs", type=int, default=20000)
    p.add_argument("--val-pairs", type=int, default=1000)
    p.add_argument("--drop", type=float, default=0.2, help="tỉ lệ cặp có NLL cao nhất bị bỏ")
    p.add_argument("--min-words", type=int, default=5)
    p.add_argument("--max-words", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse-scores", action="store_true", help="dùng NLL đã chấm trong data/raw/mtet/")
    args = p.parse_args()

    blocked = keys_of(read_flores("devtest")) | keys_of(read_flores("dev")) | keys_of(read_opus("test"))
    raw = DATA / "raw" / "mtet"
    val_rows = pq.read_table(raw / "validation.parquet").to_pylist()
    shard = pq.ParquetFile(raw / "train-00000.parquet")
    groups = list(range(shard.num_row_groups))
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    train_rows = shard.read_row_groups(groups[:15]).to_pylist()
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    val_stats, train_stats = Counter(), Counter()
    need = lambda n: int(n / (1 - args.drop)) + 1
    val = select(val_rows, args, blocked, need(args.val_pairs), val_stats)
    train = select(train_rows, args, blocked | keys_of(val), need(args.train_pairs), train_stats)

    from finetune import encode, load_base, sentence_nll

    if not args.reuse_scores:
        tok, model = load_base()
    report = {"args": {k: v for k, v in vars(args).items() if k != "reuse_scores"}, "train_filter": dict(train_stats.most_common()),
              "val_filter": dict(val_stats.most_common())}
    for name, pairs, limit in (("val", val, args.val_pairs), ("train", train, args.train_pairs)):
        rows = [{"en": e, "vi": v} for e, v in pairs]
        scored = raw / f"scored.{name}.jsonl"
        if args.reuse_scores:
            old = read_jsonl(scored)
            if [(r["en"], r["vi"]) for r in old] != pairs:
                raise SystemExit(f"{scored} không khớp cấu hình hiện tại, hãy bỏ --reuse-scores")
            rows = old
        else:
            examples = encode(tok, rows, ("en-vi",), max_len=10_000)
            for r, s in zip(rows, sentence_nll(model, examples, tok.pad_token_id)):
                r["nll"] = round(s, 3)
            write_jsonl(scored, rows)
        cut = sorted(r["nll"] for r in rows)[int(len(rows) * (1 - args.drop)) - 1]
        kept = [r for r in rows if r["nll"] <= cut][:limit]
        write_jsonl(DATA / f"{name}.mtet.jsonl",
                    [{"id": f"mtet-{name}-{i}", "en": detok(r["en"]), "vi": detok(r["vi"])} for i, r in enumerate(kept)])
        report[name] = {"truoc_loc_nll": len(rows), "nguong_nll": cut, "giu_lai": len(kept),
                        "sha256": sha256(DATA / f"{name}.mtet.jsonl")}
    # Bản lọc chặt cho thử nghiệm: STRICT cặp train có NLL thấp nhất (biến rows lúc này là train).
    cut = sorted(r["nll"] for r in rows)[min(STRICT, len(rows)) - 1]
    strict = [r for r in rows if r["nll"] <= cut][:STRICT]
    write_jsonl(DATA / "train.mtet.strict.jsonl",
                [{"id": f"mtet-strict-{i}", "en": detok(r["en"]), "vi": detok(r["vi"])} for i, r in enumerate(strict)])
    report["train_strict"] = {"nguong_nll": cut, "giu_lai": len(strict),
                              "sha256": sha256(DATA / "train.mtet.strict.jsonl")}
    with open(DATA / "stats.mtet.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
