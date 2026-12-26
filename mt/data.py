"""Đọc cặp câu MTet, lọc, mã hóa SentencePiece và gom batch theo số token."""

import json
import re
import unicodedata
from pathlib import Path

PAD, UNK, BOS, EOS = 0, 1, 2, 3
# Token đặt đầu câu nguồn để báo ngôn ngữ đích; một mô hình dịch được cả hai chiều.
TAGS = {"en": "<2en>", "vi": "<2vi>"}
DIRECTIONS = {"en-vi": ("en", "vi"), "vi-en": ("vi", "en")}
VI_CHARS = re.compile(
    "[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]", re.IGNORECASE)


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def target_lang(prompt, source):
    """Suy ra ngôn ngữ đích từ câu lệnh của MTet (có nhiều mẫu câu lệnh, cả Anh lẫn Việt)."""
    head = prompt.replace(source, " ").lower()
    vi = "vietnamese" in head or "tiếng việt" in head
    en = "english" in head or "tiếng anh" in head
    if vi != en:
        return "vi" if vi else "en"
    return None


def parse_row(row):
    """Trả về (câu tiếng Anh, câu tiếng Việt) hoặc None nếu không xác định được chiều dịch."""
    source, target = row["translation"]["source"], row["translation"]["target"]
    lang = target_lang(row.get("prompt") or "", source)
    if lang is None:
        source_vi, target_vi = bool(VI_CHARS.search(source)), bool(VI_CHARS.search(target))
        if source_vi == target_vi:
            return None
        lang = "vi" if target_vi else "en"
    en, vi = (source, target) if lang == "vi" else (target, source)
    return clean(en), clean(vi)


def keep(en, vi, max_words=100, max_ratio=3.0):
    a, b = len(en.split()), len(vi.split())
    if not (1 <= a <= max_words and 1 <= b <= max_words) or en == vi:
        return False
    return max(a, b) <= max_ratio * min(a, b) + 3


def read_pairs(path, limit=None):
    pairs = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            pairs.append((row["en"], row["vi"]))
            if limit and len(pairs) >= limit:
                break
    return pairs


def write_pairs(path, pairs):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for en, vi in pairs:
            stream.write(json.dumps({"en": en, "vi": vi}, ensure_ascii=False) + "\n")


def load_spm(path):
    import sentencepiece as spm
    # Nạp qua bytes để không phụ thuộc cách SentencePiece xử lý đường dẫn Unicode trên Windows.
    return spm.SentencePieceProcessor(model_proto=Path(path).read_bytes())


def encode_source(sp, text, tgt_lang, max_len):
    return [sp.piece_to_id(TAGS[tgt_lang])] + sp.encode(clean(text))[:max_len - 2] + [EOS]


def build_examples(sp, pairs, direction, max_len):
    """Mỗi ví dụ là (ids nguồn có thẻ ngôn ngữ đích và EOS, ids đích chưa có BOS/EOS)."""
    en_ids = sp.encode([en for en, _ in pairs])
    vi_ids = sp.encode([vi for _, vi in pairs])
    to_en, to_vi = sp.piece_to_id(TAGS["en"]), sp.piece_to_id(TAGS["vi"])
    examples = []
    for en, vi in zip(en_ids, vi_ids):
        en, vi = en[:max_len - 2], vi[:max_len - 2]
        if direction in ("en-vi", "both"):
            examples.append(([to_vi] + en + [EOS], vi))
        if direction in ("vi-en", "both"):
            examples.append(([to_en] + vi + [EOS], en))
    return examples


def make_batches(lengths, max_tokens, rng, pool=20000):
    """Gom câu gần độ dài vào một batch sao cho (số câu × câu dài nhất) không vượt max_tokens."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), pool):
        batch, longest = [], 0
        for index in sorted(order[start:start + pool], key=lengths.__getitem__):
            if batch and max(longest, lengths[index]) * (len(batch) + 1) > max_tokens:
                batches.append(batch)
                batch, longest = [], 0
            batch.append(index)
            longest = max(longest, lengths[index])
        if batch:
            batches.append(batch)
    rng.shuffle(batches)
    return batches


def pad(sequences, device=None):
    import torch
    width = max(map(len, sequences))
    return torch.tensor([s + [PAD] * (width - len(s)) for s in sequences], dtype=torch.long,
                        device=device)


def collate(examples, indices, device=None):
    src = pad([examples[i][0] for i in indices], device)
    tgt_in = pad([[BOS] + examples[i][1] for i in indices], device)
    tgt_out = pad([examples[i][1] + [EOS] for i in indices], device)
    return src, tgt_in, tgt_out
