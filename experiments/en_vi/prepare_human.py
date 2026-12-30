"""Tạo tập train/val cho E2 từ hai bộ do người dịch: NTREX-128 và WMT24++ (en-vi).

Hai bộ này vốn là tập đánh giá: đã dùng để train thì không được dùng để chấm điểm nữa.

  python download_data.py --human
  python prepare_human.py
"""
import json
import random
from collections import Counter

from common import DATA, write_jsonl
from download_data import sha256
from prepare_data import clean, key, keys_of, read_flores, read_opus

VAL_PAIRS, MAX_WORDS, SEED = 200, 120, 42


def read_pairs():
    raw = DATA / "raw" / "human"
    en, vi = ((raw / f"ntrex.{x}.txt").read_text(encoding="utf-8").splitlines() for x in ("eng", "vie"))
    for a, b in zip(en, vi, strict=True):
        yield "ntrex", a, b, None
    for line in (raw / "wmt24pp.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        yield "wmt24pp", r["source"], r["target"], "nguon_loi" if r["is_bad_source"] else None


def main():
    blocked = keys_of(read_flores("devtest")) | keys_of(read_flores("dev")) | keys_of(read_opus("test"))
    seen, rows, stats = set(), [], Counter()
    for origin, en, vi, why in read_pairs():
        en, vi = clean(en), clean(vi)
        keys = {"en:" + key(en), "vi:" + key(vi)}
        words = [len(en.split()), len(vi.split())]
        if why is None:
            why = ("rong" if not min(words) else "qua_dai" if max(words) > MAX_WORDS else
                   "trung_test" if keys & blocked else "trung_lap" if keys & seen else None)
        stats[f"{origin}:{why or 'giu_lai'}"] += 1
        if why is None:
            seen |= keys
            rows.append({"en": en, "vi": vi, "origin": origin})
    random.Random(SEED).shuffle(rows)
    report = {"loc": dict(sorted(stats.items()))}
    for name, part in (("val", rows[:VAL_PAIRS]), ("train", rows[VAL_PAIRS:])):
        path = DATA / f"{name}.human.jsonl"
        write_jsonl(path, [{"id": f"human-{name}-{i}", **r} for i, r in enumerate(part)])
        report[name] = {"cap": len(part), "sha256": sha256(path)}
    with open(DATA / "stats.human.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
