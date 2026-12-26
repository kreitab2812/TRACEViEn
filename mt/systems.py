"""Các hệ dịch để so sánh. Mỗi hệ là một hàm (câu nguồn, src_lang, tgt_lang) -> câu dịch.

  ckpt:<thư mục>      checkpoint train bằng mt.train
  envit5              VietAI/envit5-translation
  vinai               vinai/vinai-translate-{en2vi,vi2en}-v2 (cần đăng nhập Hugging Face và
                      chấp nhận điều khoản trên trang mô hình)
  hf-chat:<model id>  LLM hội thoại bất kỳ trên Hugging Face (ví dụ một bản Qwen), dịch zero-shot
  copy                chép nguyên câu nguồn; mốc dưới để kiểm tra luồng chấm
"""

import re

NAMES = {"en": "English", "vi": "Vietnamese"}


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def checkpoint_system(path, beam=4, batch_size=32):
    from .decode import Translator
    translator = Translator(path)
    return lambda texts, src, tgt: translator.translate(texts, tgt, beam=beam,
                                                        batch_size=batch_size)


def envit5_system(batch_size=16, beam=4):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name, device = "VietAI/envit5-translation", _device()
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def translate(texts, src, tgt):
        outputs = []
        for chunk in _batches(texts, batch_size):
            # Mô hình nhận tiền tố ngôn ngữ nguồn và sinh ra tiền tố ngôn ngữ đích.
            batch = tokenizer([f"{src}: {t}" for t in chunk], return_tensors="pt", padding=True,
                              truncation=True, max_length=512).to(device)
            ids = model.generate(**batch, max_length=512, num_beams=beam)
            outputs += [re.sub(r"^(en|vi):\s*", "", line)
                        for line in tokenizer.batch_decode(ids, skip_special_tokens=True)]
        return outputs
    return translate


def vinai_system(batch_size=16, beam=5):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    codes, device, loaded = {"en": "en_XX", "vi": "vi_VN"}, _device(), {}

    @torch.inference_mode()
    def translate(texts, src, tgt):
        if (src, tgt) not in loaded:
            name = f"vinai/vinai-translate-{src}2{tgt}-v2"
            loaded[src, tgt] = (AutoTokenizer.from_pretrained(name, src_lang=codes[src]),
                                AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval())
        tokenizer, model = loaded[src, tgt]
        start = tokenizer.convert_tokens_to_ids(codes[tgt])
        outputs = []
        for chunk in _batches(texts, batch_size):
            batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                              max_length=512).to(device)
            ids = model.generate(**batch, decoder_start_token_id=start, num_beams=beam,
                                 early_stopping=True, max_length=512)
            outputs += tokenizer.batch_decode(ids, skip_special_tokens=True)
        return outputs
    return translate


def chat_system(name, batch_size=8, max_new_tokens=256):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto").to(device).eval()

    @torch.inference_mode()
    def translate(texts, src, tgt):
        outputs = []
        for chunk in _batches(texts, batch_size):
            prompts = [tokenizer.apply_chat_template(
                [{"role": "user", "content":
                  f"Translate the following {NAMES[src]} text into {NAMES[tgt]}. "
                  f"Reply with the translation only.\n\n{text}"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for text in chunk]
            batch = tokenizer(prompts, return_tensors="pt", padding=True,
                              add_special_tokens=False).to(device)
            ids = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
            new = ids[:, batch.input_ids.size(1):]
            outputs += [" ".join(line.split())
                        for line in tokenizer.batch_decode(new, skip_special_tokens=True)]
        return outputs
    return translate


def build(spec):
    if spec == "copy":
        return lambda texts, src, tgt: list(texts)
    if spec == "envit5":
        return envit5_system()
    if spec == "vinai":
        return vinai_system()
    kind, _, value = spec.partition(":")
    if kind == "ckpt" and value:
        return checkpoint_system(value)
    if kind == "hf-chat" and value:
        return chat_system(value)
    raise ValueError(f"Không hiểu hệ dịch '{spec}'. Xem docstring của mt/systems.py.")
