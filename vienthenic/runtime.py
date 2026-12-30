"""Opt-in local CUDA generation. Importing this module never imports torch."""

from functools import lru_cache
import importlib.util
from . import GEMMA, BYT5
from .assets import GEMMA_SPEC, metadata, gemma
from .dictionary import languages, installed
from .router import InvalidOutput, Unavailable
from copy import deepcopy


def gemmax_prompt(text, direction):
    names = {"en": "English", "vi": "Vietnamese"}
    src, dst = (names[k] for k in direction.split("-"))
    return f"Translate this from {src} to {dst}:\n{src}: {text}\n{dst}:"


def prompt(text, src, dst, task, meta):
    if task == "zero_shot":
        if not meta["visits"].get(f"{src}-{dst}/word") or meta["visits"].get(
            f"{src}-{dst}/sentence"
        ):
            raise ValueError("Zero-shot chỉ dành cho chiều có từ và thiếu câu.")
        return f"{src} to {dst}: {text}"
    if not meta["visits"].get(f"{src}-{dst}/{task}"):
        raise ValueError("Checkpoint chưa học chiều hoặc nhiệm vụ này.")
    tag = "" if task == "sentence" else task + " "
    return f"{tag}{src} to {dst}: {text}"


def available():
    try:
        metadata()
        byt5 = True
    except (OSError, ValueError, KeyError, TypeError):
        byt5 = False
    files = GEMMA_SPEC["files"]
    bridge = all(
        (GEMMA / name).is_file() and (GEMMA / name).stat().st_size == spec["size"]
        for name, spec in files.items()
        if name not in {"LICENSE", "NOTICE", "README.md"}
    )
    return dict(byt5=byt5, gemma=bridge)


def status(enabled, external_bridge=False):
    return dict(
        languages=deepcopy(languages()),
        dictionary=installed(),
        gpu_enabled=enabled,
        external_bridge=external_bridge,
        models=available(),
        checkpoint=7500,
        hybrid=True,
        sentence_trained=[k for k, v in languages().items() if v["sentence"]],
        dictionary_first=[k for k, v in languages().items() if not v["sentence"]],
        version="ViEnThenic",
        max_chars=1500,
    )


@lru_cache(maxsize=2)
def verify_weights(kind):
    if kind == "byt5":
        metadata(verify=True)
    else:
        gemma(runtime=True)


def load_engine(kind):
    """Called only by translate with opt-in CUDA, after validation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    if kind not in ("gemmax2", "byt5") or not torch.cuda.is_available():
        raise Unavailable("Cần GPU CUDA và PyTorch tương thích.")
    verify_weights(kind)
    bridge = kind == "gemmax2"
    folder = GEMMA if bridge else BYT5
    meta = None if bridge else metadata()
    options = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(folder, use_fast=bridge, **options)
    if bridge:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            folder,
            dtype=dtype,
            attn_implementation="eager",
            use_safetensors=True,
            **options,
        )
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            folder, dtype=torch.float32, use_safetensors=True, **options
        )
    model = model.to("cuda:0").eval()

    @torch.inference_mode()
    def generate(src, dst, text, task, attempt):
        prefix = (
            gemmax_prompt(text, src + "-" + dst)
            if bridge
            else prompt(text, src, dst, task, meta)
        )
        inputs = tok(
            prefix, return_tensors="pt", truncation=False, return_token_type_ids=False
        )
        length = inputs.input_ids.shape[1]
        if length > (model.config.max_position_embeddings - 512 if bridge else 512):
            raise ValueError("Câu dài quá giới hạn. Hãy tách thành câu ngắn hơn.")
        kwargs = dict(max_new_tokens=512, do_sample=False, num_beams=1, use_cache=True)
        if attempt > 1 and not bridge:
            kwargs.update(num_beams=3, early_stopping=True, no_repeat_ngram_size=32)
        ids = model.generate(**inputs.to("cuda:0"), **kwargs)[0].tolist()
        ids = ids[length:] if bridge else ids[1:]
        if tok.eos_token_id not in ids:
            raise InvalidOutput("Bản dịch chạm giới hạn sinh.")
        return tok.decode(
            ids[: ids.index(tok.eos_token_id)],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    return generate


class Backend:
    """Retain at most one owned model in GPU memory."""

    def __init__(self, enabled=False, bridge=None):
        self.bridge = bridge
        self.enabled = enabled
        self.kind = None
        self.engine = None

    def release(self):
        if self.engine is not None:
            import gc
            import torch

            self.engine = self.kind = None
            gc.collect()
            torch.cuda.empty_cache()

    def check(self, hops, task):
        if not self.enabled:
            raise Unavailable("Chế độ tra cứu đang bật. Dịch tự động cần máy chủ GPU.")
        ready = available()
        local = False
        for src, dst in hops:
            if "en" in (src, dst):
                if self.bridge is not None:
                    continue
                if not ready["gemma"]:
                    raise Unavailable("Thiếu trọng số GemmaX2 trên máy chủ.")
            else:
                if not ready["byt5"]:
                    raise Unavailable("Thiếu trọng số ViEnThenic ByT5-small.")
                prompt("x", src, dst, task, metadata())
            local = True
        if local and not all(
            importlib.util.find_spec(x) for x in ("torch", "transformers")
        ):
            raise Unavailable("Thiếu thư viện GPU. Xem hướng dẫn cài đặt.")

    def generate(self, src, dst, text, task, attempt):
        if not self.enabled:
            raise Unavailable("Máy chủ chưa bật dịch tự động.")
        kind = "gemmax2" if "en" in (src, dst) else "byt5"
        if kind == "gemmax2" and self.bridge is not None:
            self.release()
            result = self.bridge(text, src, dst)
            if not isinstance(result, str):
                raise TypeError("en_vi(text, src, dst) phải trả về chuỗi.")
            return result
        if kind != self.kind:
            self.release()
            self.engine = load_engine(kind)
            self.kind = kind
        return self.engine(src, dst, text, task, attempt)
