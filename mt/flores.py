"""Tải FLORES-200 (bản công khai của Meta) và đọc cặp tiếng Anh – tiếng Việt."""

import tarfile
import urllib.request
from pathlib import Path

URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
CODES = {"en": "eng_Latn", "vi": "vie_Latn"}
SPLITS = ("dev", "devtest")


def _path(root, split, lang):
    return Path(root) / "flores" / f"{split}.{lang}.txt"


def download(root="data_mt"):
    """Chỉ lấy 4 tệp cần dùng ra khỏi tệp nén; không giải nén cả cây thư mục."""
    wanted = {f"flores200_dataset/{split}/{code}.{split}": _path(root, split, lang)
              for split in SPLITS for lang, code in CODES.items()}
    if all(path.is_file() for path in wanted.values()):
        return
    Path(root, "flores").mkdir(parents=True, exist_ok=True)
    archive = Path(root) / "flores" / "flores200_dataset.tar.gz"
    if not archive.is_file():
        print(f"Tải {URL}", flush=True)
        urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        for member in tar:
            target = wanted.get(member.name.removeprefix("./"))
            if target is not None and member.isfile():
                target.write_bytes(tar.extractfile(member).read())
    missing = [str(path) for path in wanted.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"Tệp nén FLORES thiếu: {missing}")


def load(split="devtest", root="data_mt"):
    """Trả về {"en": [...], "vi": [...]}; hai danh sách song song theo dòng."""
    if split not in SPLITS:
        raise ValueError(f"split phải thuộc {SPLITS}")
    download(root)
    data = {lang: _path(root, split, lang).read_text(encoding="utf-8").splitlines()
            for lang in CODES}
    if len(data["en"]) != len(data["vi"]):
        raise RuntimeError("Hai phía FLORES lệch số dòng.")
    return data
