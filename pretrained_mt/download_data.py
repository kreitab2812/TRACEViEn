"""Tải OPUS-100 en-vi và FLORES-200 vào data/raw/, kiểm tra SHA-256."""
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
FLORES = [f"{s}/{lang}.{s}" for s in ("dev", "devtest") for lang in ("eng_Latn", "vie_Latn")]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    for name, (url, expected) in FILES.items():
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
