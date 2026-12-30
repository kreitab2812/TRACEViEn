"""Dictionary evidence for a single translation leg. Never compose a sentence."""

from contextlib import closing
from functools import lru_cache
import sqlite3
import unicodedata

from . import DB
from .dictionary import TRAIN_SHA, installed


def spans(text):
    """Retain combining marks and internal apostrophes, including non-Latin scripts."""
    start = None
    for i, char in enumerate(text):
        if char.isalnum() or unicodedata.category(char).startswith("M"):
            if start is None:
                start = i
        elif start is not None:
            if char in "'’-ʼ" and text[i + 1 : i + 2].isalnum():
                continue
            yield start, i
            start = None
    if start is not None:
        yield start, len(text)


@lru_cache(maxsize=6)
def lexicon(path, stamp, lang, reverse):
    key, meaning = ("vi_key", "source") if reverse else ("source_key", "vi")
    terms = {}
    prefixes = set()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as con:
        if con.execute("SELECT sha FROM provenance").fetchone() != (TRAIN_SHA,):
            raise ValueError("Từ điển khác phiên bản.")
        rows = con.execute(
            f"""SELECT {key},{meaning},id,task,dataset,license FROM entry
            WHERE lang=? AND task!='sentence' AND (task!='gloss' OR ?=0)
            ORDER BY task='gloss',task='word',id""",
            (lang, int(reverse)),
        )
        for term, value, idx, task, dataset, license_id in rows:
            options = terms.setdefault(term, [])
            if len(options) < 5 and all(o["meaning"] != value for o in options):
                options.append(
                    dict(
                        meaning=value,
                        id=idx,
                        task=task,
                        dataset=dataset,
                        license=license_id,
                    )
                )
            for _, end in spans(term):
                if end < len(term):
                    prefixes.add(term[:end])
    return terms, prefixes


def hints(text, src, dst, path=DB):
    if not installed(path):
        raise FileNotFoundError("Thiếu từ điển SQLite. Chạy git lfs pull.")
    reverse = src == "vi"
    lang = dst if reverse else src
    terms, prefixes = lexicon(path.resolve(), path.stat().st_mtime_ns, lang, reverse)
    key, meaning = ("vi_key", "source") if reverse else ("source_key", "vi")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as con:
        con.row_factory = sqlite3.Row
        examples = [
            dict(row)
            for row in con.execute(
                f"""SELECT id,{meaning} AS meaning,dataset,license,task
            FROM entry WHERE lang=? AND {key}=? AND task='sentence' ORDER BY id LIMIT 5""",
                (lang, text.casefold()),
            )
        ]
    tokens = list(spans(text))
    if text.casefold() in terms and tokens:
        exact = terms[text.casefold()]
        return dict(
            src=src,
            dst=dst,
            text=text,
            segments=[
                dict(
                    text=text, start=0, end=len(text), options=[dict(o) for o in exact]
                )
            ],
            examples=examples,
            unknown=[],
            matched=len(tokens),
            total=len(tokens),
            coverage=1.0,
        )
    parts = []
    covered = i = 0
    while i < len(tokens):
        start, end = tokens[i]
        stop = i + 1
        options = []
        for j in range(i, len(tokens)):
            candidate = text[start : tokens[j][1]].casefold()
            if candidate in terms:
                end = tokens[j][1]
                options = terms[candidate]
                stop = j + 1
            if candidate not in prefixes:
                break
        if options:
            covered += stop - i
        parts.append(
            dict(
                text=text[start:end],
                start=start,
                end=end,
                options=[dict(o) for o in options],
            )
        )
        i = stop
    return dict(
        src=src,
        dst=dst,
        text=text,
        segments=parts,
        examples=examples,
        unknown=[p["text"] for p in parts if not p["options"]],
        matched=covered,
        total=len(tokens),
        coverage=covered / len(tokens) if tokens else 0.0,
    )
