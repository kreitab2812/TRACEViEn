"""Dịch một tập JSONL bằng GemmaX2 hoặc Hunyuan-MT, ghi bản dịch và cấu hình chạy.

Ví dụ:
  python translate.py --model gemmax2-2b --direction en-vi --test data/test.flores.jsonl
"""
import argparse
import json
import time
from pathlib import Path

from common import DIRECTIONS, ROOT, gemmax_prompt, hunyuan_prompt, read_jsonl, write_jsonl


def local_or_hub(repo):
    """Dùng bản trong models/ nếu đã tải, không thì lấy từ Hugging Face."""
    path = ROOT / "models" / repo.split("/")[1]
    return str(path) if path.exists() else repo


MODELS = {
    "gemmax2-2b": local_or_hub("xiaomi-research/GemmaX2-28-2B-v0.1"),
    "hunyuan-7b": local_or_hub("tencent/Hunyuan-MT-7B"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help=f"{list(MODELS)} hoặc đường dẫn/HF id")
    p.add_argument("--family", choices=["gemmax", "hunyuan"], help="mặc định đoán theo tên model")
    p.add_argument("--adapter", help="thư mục LoRA adapter (E2)")
    p.add_argument("--adapter-scale", type=float, default=1.0, help="nhân cường độ adapter, 0 = model gốc")
    p.add_argument("--direction", required=True, choices=DIRECTIONS)
    p.add_argument("--test", required=True, type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--limit", type=int, help="chỉ dịch N câu đầu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy/beam; > 0 thì sinh ngẫu nhiên (E3)")
    p.add_argument("--top-p", type=float, default=0.9, help="chỉ dùng khi --temperature > 0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--attn", choices=["eager", "sdpa", "flash_attention_2", "fa4"],
                   help="mặc định: eager cho GemmaX2 (sdpa bỏ qua logit softcapping), sdpa cho Hunyuan; fa4 = FlashAttention-4 (E4)")
    return p.parse_args()


def load(args, family):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if args.attn == "fa4":
        import fa4
        fa4.register()
    path = MODELS.get(args.model, args.model)
    dtype = getattr(torch, args.dtype)
    kwargs = {"dtype": dtype, "attn_implementation": args.attn, "device_map": {"": 0}}
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if args.adapter:
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer
        model = PeftModel.from_pretrained(model, args.adapter)
        if args.adapter_scale != 1.0:
            for m in model.modules():
                if isinstance(m, LoraLayer):
                    m.scale_layer(args.adapter_scale)
    return tok, model.eval()


def main():
    args = parse_args()
    family = args.family or ("hunyuan" if "hunyuan" in args.model.lower() else "gemmax")
    args.attn = args.attn or ("eager" if family == "gemmax" else "sdpa")
    if args.output is None:
        parts = [Path(args.model).name, "ft" if args.adapter else "", args.test.stem, args.direction,
                 f"n{args.limit}" if args.limit else ""]
        args.output = ROOT / "outputs" / (".".join(x for x in parts if x) + ".jsonl")

    import torch
    from transformers import set_seed

    set_seed(args.seed)
    data = read_jsonl(args.test)[: args.limit]
    src, tgt = args.direction.split("-")
    tok, model = load(args, family)

    if family == "gemmax":
        prompts, special = [gemmax_prompt(r[src], args.direction) for r in data], True
    else:
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": hunyuan_prompt(r[src], args.direction)}],
                                    tokenize=False, add_generation_prompt=False)
            for r in data
        ]
        special = False  # chat template đã chứa token đặc biệt

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    sample = args.temperature > 0
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=sample, num_beams=args.num_beams,
               temperature=args.temperature if sample else None, top_p=args.top_p if sample else None,
               top_k=0 if sample else None, repetition_penalty=1.0,
               eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id)

    order = sorted(range(len(data)), key=lambda i: len(prompts[i]))  # gom câu gần độ dài
    results, new_tokens = [None] * len(data), 0
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for b in range(0, len(order), args.batch_size):
        ids = order[b : b + args.batch_size]
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True,
                  add_special_tokens=special, return_token_type_ids=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, **gen)[:, enc["input_ids"].shape[1] :]
        for i, seq in zip(ids, out.tolist()):
            end = next((k for k, t in enumerate(seq) if t in eos), None)
            text = tok.decode(seq[:end], skip_special_tokens=True).strip()
            new_tokens += len(seq) if end is None else end + 1
            results[i] = {
                "id": data[i]["id"], "direction": args.direction,
                "src": data[i][src], "ref": data[i][tgt],
                "hyp": " ".join(text.split()),
                "truncated": end is None,  # chạm max_new_tokens mà chưa kết thúc
            }
        print(f"\r{min(b + args.batch_size, len(order))}/{len(order)}", end="", flush=True)
    seconds = time.perf_counter() - start

    write_jsonl(args.output, results)
    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "family": family, "sentences": len(data), "seconds": round(seconds, 2),
        "sentences_per_s": round(len(data) / seconds, 3),
        "new_tokens_per_s": round(new_tokens / seconds, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "truncated": sum(r["truncated"] for r in results),
        "empty": sum(not r["hyp"] for r in results),
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{json.dumps(meta, ensure_ascii=False, indent=2)}\n-> {args.output}")


if __name__ == "__main__":
    main()
