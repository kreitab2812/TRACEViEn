"""ViEnThenic • Vietnamese pivot translation and local reference data."""

import hashlib
import os
import threading
from pathlib import Path

ROOT = (
    Path(os.environ.get("VIENTHENIC_HOME", Path(__file__).resolve().parents[1]))
    .expanduser()
    .resolve()
)
GEMMA = ROOT / "models" / "GemmaX2-28-2B-v0.1"
BYT5 = ROOT / "models" / "ViEnThenic-ByT5-small"
DB = ROOT / "data" / "vienthenic.sqlite3"
TRAIN = ROOT / "data/raw/trace_ethnic_v3/v3_train.parquet"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


class ViEnThenic:
    """Share one instance per process. No GPU calls until explicitly enabled and requested."""

    def __init__(self, *, enable_gpu=False, en_vi=None):
        from .runtime import Backend

        if type(enable_gpu) is not bool or (en_vi is not None and not callable(en_vi)):
            raise TypeError("enable_gpu phải là bool, en_vi phải là hàm.")
        self._backend = Backend(enable_gpu, en_vi)
        self._lock = threading.Lock()

    def status(self):
        from .runtime import status

        return status(self._backend.enabled, self._backend.bridge is not None)

    def lookup(self, lang, text="", *, reverse=False, task="all", offset=0):
        """Search the X → vi dictionary. Pass reverse=True for vi → X."""
        from .dictionary import search

        return search(lang, text, reverse, task, offset)

    def plan(self, src, dst, task="sentence", *, hybrid=True):
        from .router import plan
        from .dictionary import languages

        return plan(src, dst, task, languages(), hybrid=hybrid)

    def translate(
        self,
        text,
        src,
        dst,
        *,
        task="sentence",
        pivot=None,
        hybrid=True,
        zero_shot=False,
    ):
        from .router import translate
        from .dictionary import languages

        with self._lock:
            return translate(
                dict(
                    text=text,
                    src=src,
                    dst=dst,
                    task=task,
                    pivot=pivot,
                    hybrid=hybrid,
                    zero_shot=zero_shot,
                ),
                languages(),
                self._backend,
            )

    def close(self):
        """Release models owned by this instance, never the caller's GemmaX2."""
        with self._lock:
            self._backend.release()
