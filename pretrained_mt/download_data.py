"""Tải OPUS-100 en-vi và FLORES-200 vào data/raw/, kiểm tra SHA-256. Thêm --mtet để tải dữ liệu E2."""
import argparse
import hashlib
import tarfile
import urllib.request

from common import DATA

RAW = DATA / "raw"
OPUS = "https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/805090dc28bf78897da9641cdf08b61287580df9/en-vi"
FILES = {
    "opus100/train.parquet": (
        f"{OPUS}/train-00000-of-00001.parquet",
        "27537bc369893219b0ac73ca56d8d1e36762fb34a7988f7b96e5c94c4b792b9d"),
    "opus100/validation.parquet": (
        f"{OPUS}/validation-00000-of-00001.parquet",
        "14cb5358d8a3583c645dfa0269255127d4c4e79833d4fbbbdabc52038f824226"),
    "opus100/test.parquet": (
        f"{OPUS}/test-00000-of-00001.parquet",
        "f53af271885d858845bdfc9b8de5477d85cb7d3211dde5b4c9078a3c192b8f03"),
    "flores/flores200_dataset.tar.gz": (
        "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
        "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"),
}
MTET = "https://huggingface.co/datasets/phongmt184172/mtet/resolve/f1ada3b8da8a6c8ea13d60c0df198a0037074357/data"
MTET_FILES = {
    "mtet/train-00000.parquet": (
        f"{MTET}/train-00000-of-00014.parquet",
        "d3df042cc847def87654a9d1f40769d51acbef2060e9630c4f8993589099d3b7"),
    "mtet/validation.parquet": (
        f"{MTET}/validation-00000-of-00001.parquet",
        "8286b8a76434af22aa2aa7f00cdbf2c98de62919c4cb5949382bb031bdbe7d62"),
}
NTREX = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/468c6b69c7f6a75d31d4743d9daba2af566cc18d/NTREX-128"
HUMAN_FILES = {
    "human/ntrex.eng.txt": (
        f"{NTREX}/newstest2019-src.eng.txt",
        "389e8f5796c66db4f646dfad33e1ec622d74767af5ef112b42a1f2cd814df3cc"),
    "human/ntrex.vie.txt": (
        f"{NTREX}/newstest2019-ref.vie.txt",
        "dd5d16cf246da57f5ccb7490ae13b8df428e7cb53e17fa04552406d657abfe3c"),
    "human/wmt24pp.jsonl": (
        "https://huggingface.co/datasets/google/wmt24pp/resolve/fd7405c06494bc66a57b25f55d217a72f96e60dc/en-vi_VN.jsonl",
        "9fa4c9d7fdea02ee03f3ea744b6f6ea5924d9d89337877cf8bacf148f81e3119"),
}
FLORES = [f"{s}/{lang}.{s}" for s in ("dev", "devtest") for lang in ("eng_Latn", "vie_Latn")]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mtet", action="store_true", help="tải thêm một phần MTet cho E2 (~320MB)")
    p.add_argument("--human", action="store_true", help="tải thêm NTREX-128 và WMT24++ cho E2 (~2MB)")
    args = p.parse_args()
    for name, (url, expected) in (FILES | (MTET_FILES if args.mtet else {}) | (HUMAN_FILES if args.human else {})).items():
        path = RAW / name
        if not (path.exists() and sha256(path) == expected):
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(url, part)
            if sha256(part) != expected:
                raise SystemExit(f"{name}: sai SHA-256, hãy chạy lại")
            part.replace(path)
        print("OK", name)

    base = RAW / "flores" / "flores200_dataset"
    with tarfile.open(RAW / "flores" / "flores200_dataset.tar.gz") as tar:
        for name in FLORES:
            target = base / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(f"./flores200_dataset/{name}").read())
    print("OK giải nén FLORES")


if __name__ == "__main__":
    main()
