"""E5: dịch bằng model diffusion theo khối (Fast-dLLM v2 1.5B) và model AR gốc của nó (Qwen2.5-1.5B-Instruct).

  python e5.py --kind diffusion --direction en-vi --test data/dev.flores.jsonl --limit 100 --output outputs/x.jsonl

Cả hai chạy batch 1 (hàm sinh của Fast-dLLM chỉ đúng với một câu) và dùng cùng prompt.
Ghi số lần chạy model (steps), số token sinh ra và thời gian của từng câu.
"""
import argparse
import json
import time
from pathlib import Path

from common import DIRECTIONS, LANG, ROOT, read_jsonl, write_jsonl

PATHS = {"diffusion": ROOT / "models" / "Fast_dLLM_v2_1.5B", "ar": ROOT / "models" / "Qwen2.5-1.5B-Instruct"}
EOS = 151645  # <|im_end|>


def prompt_ids(tok, text, direction):
    s, t = (LANG[x] for x in direction.split("-"))
    content = f"Translate the following text from {s} to {t}. Output only the translation.\n\n{text}"
    chat = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return tok(chat, add_special_tokens=False).input_ids


def load(kind, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import fa4

    fa4.register_sdpa_eff()
    tok = AutoTokenizer.from_pretrained(PATHS["ar"])  # hai model dùng chung bộ token và mẫu hội thoại
    # Code riêng của Fast-dLLM đã được đọc: chỉ định nghĩa model. sdpa_eff: tránh nhân math chậm trên Windows (E4).
    extra = {"trust_remote_code": True} if kind == "diffusion" else {"attn_implementation": "sdpa_eff"}
    model = AutoModelForCausalLM.from_pretrained(PATHS[kind], dtype=torch.bfloat16, device_map={"": 0}, **extra)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tok, model.eval()


def translate(kind, model, ids, max_new=256, threshold=0.9, small_block=8):
    """Trả về (token sinh ra, số lần chạy model)."""
    import torch

    steps = 0

    def count(*_):
        nonlocal steps
        steps += 1

    hook = model.model.register_forward_hook(count)
    x = torch.tensor([ids], device="cuda")
    try:
        with torch.inference_mode():
            if kind == "diffusion":
                out = model.generate(x, max_new_tokens=max_new, threshold=threshold, small_block_size=small_block)
            else:
                out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                                     temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                     eos_token_id=EOS, pad_token_id=EOS)
    finally:
        hook.remove()
    return out[0, len(ids):].tolist(), steps


def translate_batched(tok, model, rows, args):
    import torch

    s, t = args.direction.split("-")
    prompts = [prompt_ids(tok, r[s], args.direction) for r in rows]
    order, results = sorted(range(len(rows)), key=lambda i: len(prompts[i])), [None] * len(rows)
    for b in range(0, len(order), args.batch_size):
        idx = order[b : b + args.batch_size]
        width = max(len(prompts[i]) for i in idx)
        x = torch.tensor([[EOS] * (width - len(prompts[i])) + prompts[i] for i in idx], device="cuda")
        keep = torch.tensor([[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx], device="cuda")
        with torch.inference_mode():
            out = model.generate(x, attention_mask=keep, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                 eos_token_id=EOS, pad_token_id=EOS)[:, width:].tolist()
        for i, seq in zip(idx, out):
            done = EOS in seq
            text = tok.decode(seq[: seq.index(EOS)] if done else seq, skip_special_tokens=True)
            results[i] = {"id": rows[i]["id"], "direction": args.direction, "src": rows[i][s], "ref": rows[i][t],
                          "hyp": " ".join(text.split()), "truncated": not done}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", required=True, choices=PATHS)
    p.add_argument("--adapter")
    p.add_argument("--direction", required=True, choices=DIRECTIONS)
    p.add_argument("--test", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=1, help="chỉ cho AR, khi chỉ cần chất lượng: không đo ms/steps")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.9, help="diffusion: chấp nhận token khi xác suất vượt ngưỡng")
    p.add_argument("--small-block", type=int, default=8, help="diffusion: số token xét song song")
    args = p.parse_args()

    import torch

    if args.batch_size > 1 and args.kind != "ar":
        p.error("--batch-size chỉ dùng cho --kind ar")
    rows = read_jsonl(args.test)[: args.limit]
    s, t = args.direction.split("-")
    tok, model = load(args.kind, args.adapter)
    if args.batch_size > 1:
        write_jsonl(args.output, translate_batched(tok, model, rows, args))
        return
    opts = dict(max_new=args.max_new_tokens, threshold=args.threshold, small_block=args.small_block)
    for r in rows[:3]:  # khởi động
        translate(args.kind, model, prompt_ids(tok, r[s], args.direction), **opts)
    torch.cuda.reset_peak_memory_stats()
    results = []
    for i, r in enumerate(rows):
        ids = prompt_ids(tok, r[s], args.direction)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out, steps = translate(args.kind, model, ids, **opts)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        done = EOS in out
        text = tok.decode(out[: out.index(EOS)] if done else out, skip_special_tokens=True)
        results.append({"id": r["id"], "direction": args.direction, "src": r[s], "ref": r[t], "hyp": " ".join(text.split()),
                        "truncated": not done, "ms": round(ms, 1), "steps": steps, "tokens": len(out)})
        print(f"\r{i + 1}/{len(rows)}", end="", flush=True)
    write_jsonl(args.output, results)
    ms = sorted(r["ms"] for r in results)
    total = {k: sum(r[k] for r in results) for k in ("ms", "steps", "tokens", "truncated")}
    meta = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "sentences": len(results),
            "ms_trung_binh": round(total["ms"] / len(ms), 1), "ms_trung_vi": ms[len(ms) // 2], "ms_p90": ms[int(len(ms) * 0.9)],
            "steps_moi_cau": round(total["steps"] / len(ms), 2), "token_moi_cau": round(total["tokens"] / len(ms), 2),
            "token_moi_buoc": round(total["tokens"] / total["steps"], 2),
            "token_moi_giay": round(total["tokens"] * 1000 / total["ms"], 1), "truncated": total["truncated"],
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": torch.cuda.get_device_name(0)}
    args.output.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n" + json.dumps({k: meta[k] for k in list(meta)[10:]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
