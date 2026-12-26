"""Lấy mẫu MTet, loại câu trùng với FLORES, và huấn luyện SentencePiece dùng chung hai ngôn ngữ.

Ví dụ: python -m mt.prepare_data --out data_mt --n-train 500000
"""

import argparse
import io
import json
from collections import Counter
from pathlib import Path

from . import flores
from .data import BOS, EOS, PAD, TAGS, UNK, keep, parse_row, write_pairs

DATASET = "phongmt184172/mtet"


def collect(rows, limit, blocked, stats, seen=None):
    seen = set() if seen is None else seen
    pairs = []
    for row in rows:
        stats["read"] += 1
        pair = parse_row(row)
        if pair is None:
            stats["unknown_direction"] += 1
        elif not keep(*pair):
            stats["filtered"] += 1
        elif pair[0] in blocked or pair[1] in blocked:
            stats["in_flores"] += 1
        elif pair in seen:
            stats["duplicate"] += 1
        else:
            seen.add(pair)
            pairs.append(pair)
            if len(pairs) >= limit:
                break
    return pairs


def train_spm(pairs, path, vocab_size, model_type):
    import sentencepiece as spm
    buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=(text for pair in pairs for text in pair), model_writer=buffer,
        vocab_size=vocab_size, model_type=model_type, character_coverage=1.0,
        # Văn bản đã được chuẩn hóa NFC ở mt.data.clean. Luật "identity" cũng tránh lỗi
        # SentencePiece không đọc được bảng nmt_nfkc khi đường dẫn cài đặt có ký tự Unicode.
        normalization_rule_name="identity",
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
        user_defined_symbols=list(TAGS.values()), input_sentence_size=2_000_000,
        shuffle_input_sentence=True)
    Path(path).write_bytes(buffer.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data_mt"))
    parser.add_argument("--n-train", type=int, default=500_000, help="số cặp câu duy nhất")
    parser.add_argument("--n-valid", type=int, default=2000)
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--model-type", choices=("bpe", "unigram"), default="bpe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer", type=int, default=50_000)
    args = parser.parse_args()
    if (args.out / "train.jsonl").exists():
        parser.error(f"{args.out}/train.jsonl đã tồn tại. Hãy chọn thư mục mới.")

    from datasets import load_dataset
    args.out.mkdir(parents=True, exist_ok=True)
    blocked = {s for split in flores.SPLITS for side in flores.load(split, args.out).values()
               for s in side}

    stats = {"valid": Counter(), "train": Counter()}
    valid = collect(load_dataset(DATASET, split="validation", streaming=True),
                    args.n_valid, blocked, stats["valid"])
    # Câu đã nằm trong valid không được vào train.
    seen = set(valid)
    stream = load_dataset(DATASET, split="train", streaming=True).shuffle(
        seed=args.seed, buffer_size=args.shuffle_buffer)
    train = collect(stream, args.n_train, blocked, stats["train"], seen)

    train_spm(train, args.out / "spm.model", args.vocab_size, args.model_type)
    write_pairs(args.out / "valid.jsonl", valid)
    write_pairs(args.out / "train.jsonl", train)
    meta = dict(dataset=DATASET, seed=args.seed, shuffle_buffer=args.shuffle_buffer,
                train=len(train), valid=len(valid), vocab_size=args.vocab_size,
                model_type=args.model_type, stats=stats)
    (args.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
