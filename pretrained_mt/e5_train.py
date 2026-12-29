"""E5: fine-tune Fast-dLLM v2 (diffusion) hoặc Qwen2.5 (AR) bằng LoRA trên cùng dữ liệu, cùng cấu hình.

  python e5_train.py --kind diffusion --out runs/e5-diffusion
  python e5_train.py --kind ar --out runs/e5-ar

Diffusion theo đúng cách train trong code của Fast-dLLM v2: mỗi khối 32 token có một tỉ lệ che ngẫu nhiên, mỗi mẫu
train với một mask và mask bù của nó; các khối trước được nhìn ở dạng sạch. Phần thừa của khối cuối được lấp bằng EOS.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

from common import DATA, DIRECTIONS, read_jsonl
from e5 import EOS, load, prompt_ids
from finetune import batches

BLOCK, MASK, IGNORE = 32, 151665, -100


def encode(tok, rows, kind, directions=DIRECTIONS, max_len=320):
    out = []
    for r in rows:
        for d in directions:
            s, t = d.split("-")
            p = prompt_ids(tok, r[s], d)
            c = tok(r[t], add_special_tokens=False).input_ids + [EOS]
            if kind == "diffusion":
                c += [EOS] * (-(len(p) + len(c)) % BLOCK)
            if len(p) + len(c) <= max_len:
                out.append((p + c, len(p)))
    return out


def train_mask(n):
    """Mask nhìn được, (1, 1, 2n, 2n): nửa đầu là bản bị che, nửa sau là bản sạch."""
    import torch

    i = torch.arange(2 * n, device="cuda")
    clean, block = i >= n, (i % n) // BLOCK
    q_clean, k_clean, q_block, k_block = clean[:, None], clean[None], block[:, None], block[None]
    same = (q_block == k_block) & (q_clean == k_clean)
    return (same | (k_clean & (q_block > k_block)))[None, None]


def patch_diffusion(base):
    """Thay flex attention + torch.compile (không ổn định trên Windows) bằng SDPA với cùng mask."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    module = sys.modules[type(base).__module__]

    def attention(q, k, v, mask=None):
        groups = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    module.fused_flex_attention = attention
    type(base.model).gen_mask = lambda self, seqlen, block_size, B, H: train_mask(seqlen)


def tensors(examples, idx):
    import torch

    width = max(len(examples[i][0]) for i in idx)
    ids = torch.full((len(idx), width), EOS)
    labels = torch.full((len(idx), width), IGNORE)
    keep = torch.zeros((len(idx), width), dtype=torch.long)
    for k, i in enumerate(idx):
        seq, n = examples[i]
        ids[k, : len(seq)] = torch.tensor(seq)
        labels[k, n : len(seq)] = torch.tensor(seq[n:])
        keep[k, : len(seq)] = 1
    return ids.cuda(), labels.cuda(), keep.cuda()


def loss_sum(model, kind, examples, idx, generator=None):
    """Tổng cross-entropy và số token có loss."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    ids, labels, keep = tensors(examples, idx)
    if kind == "diffusion":
        b, n = ids.shape
        rate = 1e-3 + (1 - 1e-3) * torch.rand(b, n // BLOCK, device="cuda", generator=generator)
        hide = torch.rand(b, n, device="cuda", generator=generator) < rate.repeat_interleave(BLOCK, 1)
        hide = torch.cat([hide, ~hide]) & (labels != IGNORE).repeat(2, 1)
        ids, labels = ids.repeat(2, 1), labels.repeat(2, 1)
        labels = labels.where(hide, IGNORE)
        x = torch.cat([ids.masked_fill(hide, MASK), ids], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = base.model(input_ids=x, labels=labels, use_cache=False).last_hidden_state[:, :n]
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = base.model(input_ids=ids, attention_mask=keep, use_cache=False).last_hidden_state
    want = labels[:, 1:] != IGNORE

    def chunk(h, y):
        return F.cross_entropy(base.lm_head(h.to(base.lm_head.weight.dtype)).float(), y, reduction="sum")

    parts = [checkpoint(chunk, h, y, use_reentrant=False) if torch.is_grad_enabled() else chunk(h, y)
             for h, y in zip(hidden[:, :-1][want].split(512), labels[:, 1:][want].split(512))]
    return torch.stack(parts).sum(), int(want.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", required=True, choices=["diffusion", "ar"])
    p.add_argument("--train", type=Path, nargs="+", default=[DATA / "train.mtet.strict.jsonl", DATA / "train.human.jsonl"])
    p.add_argument("--val", type=Path, default=DATA / "dev.flores.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-pairs", type=int)
    p.add_argument("--eval-pairs", type=int, default=100)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--tokens", type=int, default=1600, help="số token tối đa mỗi lần forward, chỉ ảnh hưởng VRAM")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--saves", type=int, default=3, help="số mốc lưu adapter")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if (args.out / "log.jsonl").exists():
        p.error(f"{args.out} đã có kết quả")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    set_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(0.86)
    tok, model = load(args.kind)
    if args.kind == "diffusion":
        patch_diffusion(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    rows = [r for f in args.train for r in read_jsonl(f)]
    random.Random(args.seed).shuffle(rows)
    train = encode(tok, rows[: args.train_pairs], args.kind)
    val = encode(tok, read_jsonl(args.val)[: args.eval_pairs], args.kind)
    rng = random.Random(args.seed)
    plan = [b for _ in range(args.epochs) for b in batches(train, args.batch_size, rng)]
    marks = {round(len(plan) * (i + 1) / args.saves) for i in range(args.saves)}
    warm = max(1, len(plan) // 20)
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, len(plan) - warm)))))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(train)} mẫu, {len(plan)} bước")
    cost = 4 if args.kind == "diffusion" else 1  # hai mask bù nhau, mỗi mask kèm bản sạch
    recent, start = [], time.perf_counter()

    def evaluate(step):
        # Diffusion phải ở chế độ train để dùng mask hai nửa; dropout tắt riêng.
        model.eval()
        base = model.get_base_model()
        if args.kind == "diffusion":
            base.model.training = True
            for layer in base.model.layers:
                layer.self_attn.training = True
        gen = torch.Generator("cuda").manual_seed(0)
        total = count = 0
        with torch.no_grad():
            for idx in batches(val, 8):
                a, b = loss_sum(model, args.kind, val, idx, gen)
                total, count = total + a.item(), count + b
        model.train()
        row = {"step": step, "dev": round(total / count, 4), "train": round(sum(recent) / len(recent), 4) if recent else None,
               "minutes": round((time.perf_counter() - start) / 60, 2),
               "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        recent.clear()
        with open(args.out / "log.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)
        torch.cuda.empty_cache()

    evaluate(0)
    model.train()
    for step, idx in enumerate(plan, 1):
        width = max(len(train[i][0]) for i in idx)
        micro = max(1, args.tokens // (width * cost))
        total = count = 0
        for s in range(0, len(idx), micro):
            loss, n = loss_sum(model, args.kind, train, idx[s : s + micro])
            loss.backward()
            total, count = total + loss.item(), count + n
        if not math.isfinite(total):
            raise SystemExit(f"loss không hữu hạn ở bước {step}")
        for x in params:
            x.grad /= count
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        recent.append(total / count)
        if step in marks:
            evaluate(step)
            model.save_pretrained(args.out / f"step-{step}")
    meta = {**{k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
               for k, v in vars(args).items()}, "steps": len(plan), "examples": len(train),
            "minutes": round((time.perf_counter() - start) / 60, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2), "gpu": torch.cuda.get_device_name(0)}
    (args.out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
