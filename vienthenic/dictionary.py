"""Read-only lookup in the training split. No model or network dependencies."""

import hashlib
import json
import sqlite3
import tempfile
import unicodedata
from contextlib import closing
from pathlib import Path

from . import DB, TRAIN, checksum
from functools import lru_cache

MANIFEST = Path(__file__).with_name("languages.json")
TASKS = ("word", "phrase", "gloss", "sentence")
TRAIN_SHA = "faf1bc63b558b5426bf571156e0aa20303efacb4bf5106c63e274b1da8519035"
ENTRIES_SHA = "a90d965545f853d8b8720ab7868f32f93d3888699e63080959698dbba041212b"


def normalize(text):
    if not isinstance(text, str) or len(text) > 1500 or "\x00" in text:
        raise ValueError("Văn bản phải là chuỗi tối đa 1.500 ký tự.")
    return unicodedata.normalize("NFC", " ".join(text.split()))


@lru_cache(maxsize=1)
def languages():
    return json.loads(MANIFEST.read_text(encoding="utf8"))


def installed(path=DB):
    try:
        with path.open("rb") as f:
            return f.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def verify_database(path=DB):
    if not installed(path):
        raise ValueError(
            "Thiếu SQLite. Chạy git lfs pull hoặc python -m vienthenic.dictionary"
        )
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as con:
        if con.execute("PRAGMA quick_check").fetchall() != [("ok",)] or con.execute(
            "SELECT sha FROM provenance"
        ).fetchall() != [(TRAIN_SHA,)]:
            raise ValueError("Từ điển bị hỏng hoặc sai nguồn")
        actual = {
            (lang, task): n
            for lang, task, n in con.execute(
                "SELECT lang,task,count(*) FROM entry GROUP BY lang,task"
            )
        }
        expected = {
            (lang, task): values[task]
            for lang, values in languages().items()
            for task in TASKS
            if values[task]
        }
        if actual != expected:
            raise ValueError("Sai số mục theo ngôn ngữ hoặc nhiệm vụ")
        digest = hashlib.sha256()
        for row in con.execute(
            "SELECT id,lang,task,source,vi,source_key,vi_key,dataset,license FROM entry ORDER BY rowid"
        ):
            digest.update(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()
            )
        if digest.hexdigest() != ENTRIES_SHA:
            raise ValueError("Nội dung từ điển không khớp với tập train v3.")
        return dict(con.execute("SELECT lang,count(*) FROM entry GROUP BY lang"))


def build(source=TRAIN, dest=DB):
    import pyarrow.parquet as pq

    m = languages()
    if checksum(source) != TRAIN_SHA:
        raise ValueError("Chỉ tạo từ điển từ v3_train.parquet đã xác minh.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "db"
        with closing(sqlite3.connect(path)) as con, con:
            con.execute("""CREATE TABLE entry(
                id TEXT PRIMARY KEY, lang TEXT NOT NULL, task TEXT NOT NULL,
                source TEXT NOT NULL, vi TEXT NOT NULL, source_key TEXT NOT NULL, vi_key TEXT NOT NULL,
                dataset TEXT, license TEXT)""")
            for batch in pq.ParquetFile(source).iter_batches(batch_size=4096):
                rows = []
                for r in batch.to_pylist():
                    lang, task = r["language"], r["task"]
                    if lang not in m or task not in TASKS:
                        raise ValueError("Ngôn ngữ hoặc nhiệm vụ không hợp lệ")
                    src, vi = normalize(r["source"]), normalize(r["vi"])
                    if not src or not vi:
                        raise ValueError("Mục từ trống")
                    rows.append(
                        (
                            r["id"],
                            lang,
                            task,
                            src,
                            vi,
                            src.casefold(),
                            vi.casefold(),
                            r["dataset"],
                            r["license_spdx"],
                        )
                    )
                con.executemany("INSERT INTO entry VALUES(?,?,?,?,?,?,?,?,?)", rows)
            con.execute("CREATE INDEX src_idx ON entry(lang,source_key)")
            con.execute("CREATE INDEX vi_idx ON entry(lang,vi_key)")
            counts = dict(con.execute("SELECT lang,count(*) FROM entry GROUP BY lang"))
            if counts != {lang: sum(x[t] for t in TASKS) for lang, x in m.items()}:
                raise ValueError("Sai số lượng tra cứu")
            con.execute("CREATE TABLE provenance(sha TEXT)")
            con.execute("INSERT INTO provenance VALUES(?)", (TRAIN_SHA,))
            if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("Chỉ mục bị lỗi")
        verify_database(path)
        path.replace(dest)
    return counts


def search(lang, text="", reverse=False, task="all", offset=0, path=DB):
    if not isinstance(lang, str) or lang not in languages() or type(reverse) != bool:
        raise ValueError("Chọn một mã ngôn ngữ và chiều tra cứu hợp lệ.")
    if task not in ("all", *TASKS) or (reverse and task == "gloss"):
        raise ValueError("Chỉ giải nghĩa về tiếng Việt.")
    if type(offset) != int or not 0 <= offset <= 107878:
        raise ValueError("Vị trí trang không hợp lệ.")
    if not installed(path):
        raise FileNotFoundError(
            "Thiếu SQLite. Chạy git lfs pull hoặc python -m vienthenic.dictionary"
        )
    query = normalize(text).casefold()
    key = "vi_key" if reverse else "source_key"
    field = "vi" if reverse else "source"
    target = "source" if reverse else "vi"
    where = ["lang=:lang"]
    if task != "all":
        where.append("task=:task")
    if reverse:
        where.append("task!='gloss'")
    if query:
        where.append(f"instr({key},:q)>0")
    page = 15
    sql = f"""SELECT id,task,{field} AS term,{target} AS meaning,dataset,license,
          CASE WHEN {key}=:q THEN 0 WHEN instr({key},:q)=1 THEN 1 ELSE 2 END AS rank
          FROM entry WHERE {" AND ".join(where)}
          ORDER BY rank,task='sentence',length({key}),{key},id LIMIT :limit OFFSET :offset"""
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as con:
        if con.execute("SELECT sha FROM provenance").fetchone() != (TRAIN_SHA,):
            raise ValueError("Từ điển khác phiên bản.")
        con.row_factory = sqlite3.Row
        rows = con.execute(
            sql, dict(lang=lang, task=task, q=query, limit=page + 1, offset=offset)
        ).fetchall()
    return dict(
        items=[dict(x) for x in rows[:page]],
        more=len(rows) > page,
        offset=offset,
        page=page,
    )


if __name__ == "__main__":
    counts = build()
    print(DB, len(counts), "mã", sum(counts.values()), "cặp")
