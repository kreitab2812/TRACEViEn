"""Phần dùng chung: đường dẫn, JSONL, hướng dịch và prompt."""
import json
import os
import sys
from pathlib import Path

# Windows mặc định cp1252 khi ghi log ra file/pipe, in tiếng Việt sẽ lỗi.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
# Để cache HF trong dự án (ổ C sắp đầy); biến môi trường có sẵn vẫn được ưu tiên.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
DATA = ROOT / "data"
LANG = {"en": "English", "vi": "Vietnamese"}
DIRECTIONS = ("en-vi", "vi-en")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gemmax_prompt(text, direction):
    """Đúng mẫu trên model card GemmaX2-28."""
    s, t = (LANG[x] for x in direction.split("-"))
    return f"Translate this from {s} to {t}:\n{s}: {text}\n{t}:"


def hunyuan_prompt(text, direction):
    """Đúng mẫu XX<=>XX (không có tiếng Trung) trên model card Hunyuan-MT."""
    t = LANG[direction.split("-")[1]]
    return (
        f"Translate the following segment into {t}, "
        f"without additional explanation.\n\n{text}"
    )


def build_example(row, direction):
    """Mẫu SFT cho GemmaX2: loss chỉ nên tính trên `completion` (+ EOS).

    Không thêm dấu cách đầu bản dịch: GemmaX2 gốc sinh thẳng "Hôm", không phải " Hôm".
    """
    s, t = direction.split("-")
    return {"prompt": gemmax_prompt(row[s], direction), "completion": row[t]}
