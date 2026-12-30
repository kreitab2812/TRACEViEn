"""Lọc OPUS-100 en-vi, chia tập và tạo dữ liệu SFT hai chiều.

Quy tắc chống rò rỉ: chia theo CẶP câu trước, đảo chiều sau; mọi cặp train/val có
câu Anh HOẶC câu Việt xuất hiện trong bất kỳ tập test/FLORES nào đều bị loại.
"""
import argparse
import json
import random
import re
import unicodedata
from collections import Counter

import pyarrow.parquet as pq

from common import DATA, build_example, write_jsonl
from download_data import sha256

RAW = DATA / "raw"
# Chữ chỉ có trong tiếng Việt (không lấy é, à, ô... vì tiếng Anh/Pháp cũng dùng).
VI_ONLY = re.compile(r"[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)
WORD = re.compile(r"\w+")
NUM = re.compile(r"\d+")
JUNK = re.compile(r"https?://|www\.|[<>{}\[\]|♪#=\\�]|\.\.\.\s*\.\.\.")


def clean(s):
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^[-–—]\s*", "", s)  # gạch đầu dòng hội thoại của phụ đề


def key(s):
    """Khoá so trùng: bỏ hoa/thường và dấu câu."""
    return " ".join(WORD.findall(unicodedata.normalize("NFC", s).lower()))


def reject_reason(en, vi, min_words, max_words):
    if not en or not vi:
        return "rong"
    n_en, n_vi = len(en.split()), len(vi.split())
    if min(n_en, n_vi) < min_words:
        return "qua_ngan"
    if max(n_en, n_vi) > max_words:
        return "qua_dai"
    if JUNK.search(en) or JUNK.search(vi):
        return "ky_tu_rac"
    if VI_ONLY.search(en) or not VI_ONLY.search(vi):
        return "sai_ngon_ngu"
    if not 0.6 <= n_vi / n_en <= 2.0:
        return "lech_do_dai"
    if sorted(NUM.findall(en)) != sorted(NUM.findall(vi)):
        return "lech_so"
    # Nhiều câu/lượt thoại bị gộp là nguồn lệch cặp chính của phụ đề.
    if " - " in en or " - " in vi:
        return "gop_thoai"
    if len(re.findall(r"[.?!]+(?:\s|$)", en)) != len(re.findall(r"[.?!]+(?:\s|$)", vi)):
        return "lech_so_cau"
    return None


def read_opus(split):
    col = pq.read_table(RAW / "opus100" / f"{split}.parquet")["translation"].to_pylist()
    return [(r["en"], r["vi"]) for r in col]


def read_flores(split):
    base = RAW / "flores" / "flores200_dataset" / split
    en, vi = (
        (base / f"{lang}.{split}").read_text(encoding="utf-8").splitlines()
        for lang in ("eng_Latn", "vie_Latn")
    )
    assert len(en) == len(vi)
    return list(zip(en, vi))


def rows(pairs, prefix):
    return [{"id": f"{prefix}-{i}", "en": e, "vi": v} for i, (e, v) in enumerate(pairs)]


def select(pairs, args, blocked, stats, limit):
    pairs = list(pairs)
    random.Random(args.seed).shuffle(pairs)
    seen, out = set(blocked), []
    for en, vi in pairs:
        en, vi = clean(en), clean(vi)
        why = reject_reason(en, vi, args.min_words, args.max_words)
        k_en, k_vi = "en:" + key(en), "vi:" + key(vi)
        if why is None and (k_en in blocked or k_vi in blocked):
            why = "trung_test"
        elif why is None and (k_en in seen or k_vi in seen):
            why = "trung_lap"
        stats[why or "giu_lai"] += 1
        if why is None:
            seen.update((k_en, k_vi))
            if len(out) < limit:
                out.append((en, vi))
    return out


def keys_of(pairs):
    return {k for e, v in pairs for k in ("en:" + key(e), "vi:" + key(v))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-pairs", type=int, default=20000)
    p.add_argument("--val-pairs", type=int, default=1000)
    p.add_argument("--min-words", type=int, default=5)
    p.add_argument("--max-words", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    flores_test, flores_dev = read_flores("devtest"), read_flores("dev")
    opus_test = read_opus("test")  # giữ nguyên bản gốc để so được với công bố khác
    blocked = keys_of(flores_test) | keys_of(flores_dev) | keys_of(opus_test)

    val_stats, train_stats = Counter(), Counter()
    val = select(read_opus("validation"), args, blocked, val_stats, args.val_pairs)
    train = select(
        read_opus("train"), args, blocked | keys_of(val), train_stats, args.train_pairs
    )

    write_jsonl(DATA / "test.flores.jsonl", rows(flores_test, "flores-devtest"))
    write_jsonl(DATA / "dev.flores.jsonl", rows(flores_dev, "flores-dev"))
    write_jsonl(DATA / "test.opus.jsonl", rows(opus_test, "opus-test"))
    write_jsonl(DATA / "val.jsonl", rows(val, "val"))
    write_jsonl(DATA / "train.jsonl", rows(train, "train"))

    # Đảo chiều SAU khi chia tập, rồi trộn hai chiều.
    for name, pairs in (("train", train), ("val", val)):
        sft = [
            {"id": f"{r['id']}-{d}", "direction": d, **build_example(r, d)}
            for r in rows(pairs, name)
            for d in ("en-vi", "vi-en")
        ]
        random.Random(args.seed).shuffle(sft)
        write_jsonl(DATA / f"sft.{name}.jsonl", sft)

    report = {
        "args": vars(args),
        "sizes": {
            "train_pairs": len(train), "val_pairs": len(val),
            "test_flores": len(flores_test), "dev_flores": len(flores_dev),
            "test_opus": len(opus_test),
        },
        "train_filter": dict(train_stats.most_common()),
        "val_filter": dict(val_stats.most_common()),
        # Để các thành viên đối chiếu: cùng mã nghĩa là cùng dữ liệu.
        "sha256": {p.name: sha256(p) for p in sorted(DATA.glob("*.jsonl"))
                   if not any(x in p.name for x in (".mtet.", ".human."))},
    }
    (DATA / "stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
