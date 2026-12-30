"""Prepare verified, local-only model directories without importing PyTorch."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

from . import BYT5, GEMMA, TRAIN, checksum

BUNDLE = "TRACE_B6_candidate.zip"
PACKAGE_SHA = "1a1ca266989f2ff22f7a5b3abe1cda6ed02d5d2a6269411073491155437b3665"
WEIGHTS_SHA = "4c13da1b3293715e85745bd56cd2171696eb3ce6043a9a8114c7036fe275824d"
WEIGHTS_SIZE = 1198571496
GEMMA_SPEC = json.loads(
    Path(__file__).with_name("gemmax2.json").read_text(encoding="utf8")
)


def verify_gemma(path, spec):
    if path.stat().st_size != spec["size"]:
        raise ValueError(f"Sai kích thước {path.name}")
    if "sha256" in spec:
        if checksum(path) != spec["sha256"]:
            raise ValueError(f"Sai SHA256 {path.name}")
    else:
        blob = path.read_bytes()
        if (
            hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
            != spec["git_blob"]
        ):
            raise ValueError(f"Sai phiên bản {path.name}")


def gemma(download=False, *, runtime=False):
    if download:
        GEMMA.mkdir(parents=True, exist_ok=True)
    for name, spec in sorted(
        GEMMA_SPEC["files"].items(), key=lambda item: item[1]["size"]
    ):
        if runtime and name in {"LICENSE", "NOTICE", "README.md"}:
            continue
        if Path(name).name != name:
            raise ValueError(name)
        path = GEMMA / name
        if not path.exists() and download:
            url = f"https://huggingface.co/{GEMMA_SPEC['repo']}/resolve/{GEMMA_SPEC['revision']}/{name}"
            tmp = path.with_suffix(path.suffix + ".part")
            if not tmp.exists() or tmp.stat().st_size < spec["size"]:
                print("Tải", name, flush=True)
                subprocess.run(
                    [
                        "curl",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "-fsSL",
                        "--connect-timeout",
                        "20",
                        "--retry",
                        "2",
                        "--speed-limit",
                        "1024",
                        "--speed-time",
                        "90",
                        "-C",
                        "-",
                        "-o",
                        str(tmp),
                        url,
                    ],
                    check=True,
                )
            verify_gemma(tmp, spec)
            tmp.replace(path)
        else:
            verify_gemma(path, spec)
        if not runtime:
            print("OK", name, flush=True)


def metadata(folder=BYT5, verify=False):
    if (
        checksum(folder / "trace.json")
        != "c37d736106bf2888d272dcea18237b47cdfbf489862a839cfd14cfafb8f433ad"
    ):
        raise ValueError("Sai manifest của checkpoint 7.500")
    meta = json.loads((folder / "trace.json").read_text(encoding="utf8"))
    if (
        meta["step"] != 7500
        or meta["cfg"]["base"] != "google/byt5-small"
        or meta["cfg"]["mode"] != "B6"
        or meta["weights"]["model.safetensors"] != WEIGHTS_SHA
        or len(meta["names"]) != 35
    ):
        raise ValueError("Sai bản ViEnThenic ByT5-small")
    if (folder / "model.safetensors").stat().st_size != WEIGHTS_SIZE:
        raise ValueError("Trọng số chưa tải đủ. Chạy git lfs pull từ thư mục repo.")
    for name, digest in meta["weights"].items():
        if (
            Path(name).name != name
            or not (folder / name).is_file()
            or (verify and checksum(folder / name) != digest)
        ):
            raise ValueError(f"Tệp ByT5 thiếu hoặc sai SHA256: {name}")
    return meta


def install_byt5(source):
    if BYT5.exists():
        metadata(verify=True)
        return
    BYT5.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BYT5.parent) as d:
        tmp = Path(d)
        with ZipFile(source) as z:
            if BUNDLE in z.namelist():
                path = tmp / BUNDLE
                with z.open(BUNDLE) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 4 * 1024**2)
            else:
                path = source
        if checksum(path) != PACKAGE_SHA:
            raise ValueError("Sai SHA256 của gói đã chọn")
        folder = tmp / "model"
        folder.mkdir()
        with ZipFile(path) as z:
            for name in (
                "model.safetensors",
                "trace.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "added_tokens.json",
                "special_tokens_map.json",
                "generation_config.json",
                "config.json",
            ):
                if name in z.namelist():
                    with z.open(name) as src, (folder / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst, 4 * 1024**2)
        metadata(folder, verify=True)
        folder.rename(BYT5)
    print("OK", BYT5)


def verify_release():
    from .dictionary import verify_database, languages, TRAIN_SHA

    if checksum(TRAIN) != TRAIN_SHA:
        raise ValueError("Sai tệp v3_train.parquet")
    meta = metadata(verify=True)
    if set(meta["names"]) != set(languages()):
        raise ValueError("Sai danh sách ngôn ngữ")
    for lang, attributes in languages().items():
        for task, n in attributes.items():
            if task == "name":
                if n != meta["names"][lang]:
                    raise ValueError(lang)
                continue
            if n != meta["supported"][lang].get(task, 0):
                raise ValueError((lang, task, n))
            if n:
                for direction in (
                    [lang + "-vi"] if task == "gloss" else [lang + "-vi", "vi-" + lang]
                ):
                    if not meta["visits"].get(direction + "/" + task):
                        raise ValueError((direction, task))
    counts = verify_database()
    print(
        "OK · ViEnThenic ByT5-small · bước",
        meta["step"],
        "·",
        len(counts),
        "mã ·",
        sum(counts.values()),
        "cặp",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gemma", action="store_true")
    p.add_argument("--byt5", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--verify-gemma", action="store_true")
    args = p.parse_args()
    if args.byt5:
        install_byt5(args.byt5)
    if args.gemma or args.verify_gemma:
        gemma(args.gemma, runtime=not args.gemma)
    if args.verify:
        verify_release()
    if not any(vars(args).values()):
        p.print_help()


if __name__ == "__main__":
    main()
