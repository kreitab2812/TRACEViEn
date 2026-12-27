"""E2/E3: fine-tune GemmaX2 bằng LoRA (SFT hoặc CPO), một adapter cho cả hai chiều.

Ví dụ:
  python finetune.py --out runs/e2-mtet
  python finetune.py --out runs/e2-mtet --resume     # chạy tiếp nếu bị ngắt
  python finetune.py --out runs/smoke --train-pairs 500 --eval-every 20
  python finetune.py --cpo --out runs/e3-cpo           # E3, cần prepare_cpo.py trước
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

from common import DATA, DIRECTIONS, build_example, read_jsonl

IGNORE = -100


def encode(tok, rows, directions=DIRECTIONS, max_len=320):
    """Mỗi mẫu là (ids, độ dài prompt). Loss chỉ tính trên bản dịch và EOS."""
    out = []
    for r in rows:
        for d in directions:
            ex = build_example(r, d)
            p = tok(ex["prompt"]).input_ids  # đã có BOS
            c = tok(ex["completion"], add_special_tokens=False).input_ids + [tok.eos_token_id]
            if len(p) + len(c) <= max_len:
                out.append((p + c, len(p)))
    return out


def encode_pairs(tok, rows, max_len=320):
    """Cặp CPO xếp phẳng: mẫu 2i là chosen, 2i+1 là rejected."""
    out = []
    for r in rows:
        s, t = r["direction"].split("-")
        pair = [encode(tok, [{s: r["src"], t: r[k]}], [r["direction"]], max_len) for k in ("chosen", "rejected")]
        if all(pair):
            out += pair[0] + pair[1]
    return out


def pair_batches(examples, size, rng=None):
    longer = [max(examples[i], examples[i + 1], key=lambda e: len(e[0])) for i in range(0, len(examples), 2)]
    return batches(longer, size, rng)


def batches(examples, size, rng=None, pool=50):
    """Gom câu gần độ dài. Có rng thì xáo trộn, không thì theo thứ tự cố định."""
    order = list(range(len(examples)))
    if rng:
        rng.shuffle(order)
    step = size * pool if rng else len(order)
    result = []
    for s in range(0, len(order), step):
        chunk = sorted(order[s : s + step], key=lambda i: len(examples[i][0]))
        result += [chunk[i : i + size] for i in range(0, len(chunk), size)]
    if rng:
        rng.shuffle(result)
    return result


def token_losses(model, examples, idx, pad_id):
    """Trả về (loss từng token đích, chỉ số câu của từng token).

    Chỉ tính logits ở vị trí cần loss: từ vựng 256k nên tính hết sẽ tràn VRAM.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    width = max(len(examples[i][0]) for i in idx)
    ids = torch.full((len(idx), width), pad_id)
    mask = torch.zeros((len(idx), width), dtype=torch.long)
    labels = torch.full((len(idx), width), IGNORE)
    for k, i in enumerate(idx):
        seq, n_prompt = examples[i]
        ids[k, : len(seq)] = torch.tensor(seq)
        mask[k, : len(seq)] = 1
        labels[k, n_prompt : len(seq)] = torch.tensor(seq[n_prompt:])
    ids, mask, labels = ids.cuda(), mask.cuda(), labels.cuda()

    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = causal.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    keep = labels[:, 1:] != IGNORE
    head, cap = causal.lm_head, causal.config.final_logit_softcapping

    def chunk_loss(h, y):
        logits = head(h.to(head.weight.dtype)).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return F.cross_entropy(logits, y, reduction="none")

    # Chia nhỏ và tính lại khi backward để không giữ logits của mọi token cùng lúc.
    loss = torch.cat([
        checkpoint(chunk_loss, h, y, use_reentrant=False) if torch.is_grad_enabled() else chunk_loss(h, y)
        for h, y in zip(hidden[:, :-1][keep].split(256), labels[:, 1:][keep].split(256))])
    owner = keep.nonzero()[:, 0]
    return loss, owner


def backward_batch(model, examples, idx, pad_id, micro):
    """Backward một batch theo từng phần nhỏ để đỡ VRAM; gradient vẫn là của loss trung bình cả batch."""
    n = sum(len(examples[i][0]) - examples[i][1] for i in idx)
    width = max(len(examples[i][0]) for i in idx)
    micro = max(1, min(micro, 600 // width))  # câu dài thì chia nhỏ hơn
    total = 0.0
    for s in range(0, len(idx), micro):
        loss = token_losses(model, examples, idx[s : s + micro], pad_id)[0].sum() / n
        loss.backward()
        total += loss.item()
    return total


def cpo_terms(model, examples, pairs, pad_id):
    """Trả về (tổng NLL các token chosen, logP chosen - logP rejected của từng cặp)."""
    import torch

    loss, owner = token_losses(model, examples, [j for i in pairs for j in (2 * i, 2 * i + 1)], pad_id)
    nll = torch.zeros(2 * len(pairs), device="cuda").index_add_(0, owner, loss).view(-1, 2)
    return nll[:, 0].sum(), nll[:, 1] - nll[:, 0]


def backward_cpo(model, examples, pairs, pad_id, micro, beta, weight):
    """CPO (Xu và cộng sự, 2024): NLL(chosen) + weight * -log sigmoid(beta * (logP chosen - logP rejected))."""
    import torch.nn.functional as F

    n = sum(len(examples[2 * i][0]) - examples[2 * i][1] for i in pairs)
    width = max(len(examples[2 * i + k][0]) for i in pairs for k in (0, 1))
    micro = max(1, min(micro // 2, 300 // width))  # mỗi cặp là hai câu
    total = 0.0
    for s in range(0, len(pairs), micro):
        nll, margin = cpo_terms(model, examples, pairs[s : s + micro], pad_id)
        loss = nll / n - weight * F.logsigmoid(beta * margin).sum() / len(pairs)
        loss.backward()
        total += loss.item()
    return total


def pair_metrics(model, examples, pad_id, beta):
    """NLL của chosen, preference loss và tỉ lệ cặp model cho chosen xác suất cao hơn."""
    import torch
    import torch.nn.functional as F

    nll, margins = 0.0, []
    with torch.inference_mode():
        for idx in pair_batches(examples, 8):
            a, b = cpo_terms(model, examples, idx, pad_id)
            nll += a.item()
            margins.append(b)
    m = torch.cat(margins)
    n = sum(len(s) - p for s, p in examples[::2])
    return {"val": round(nll / n, 4), "pref_loss": round(-F.logsigmoid(beta * m).mean().item(), 4),
            "pref_acc": round((m > 0).float().mean().item(), 4)}


def sentence_nll(model, examples, pad_id, batch_size=32):
    """NLL trung bình mỗi token của từng câu."""
    import torch

    result = [0.0] * len(examples)
    with torch.inference_mode():
        for idx in batches(examples, batch_size):
            loss, owner = token_losses(model, examples, idx, pad_id)
            total = torch.zeros(len(idx), device="cuda").index_add_(0, owner, loss)
            count = torch.bincount(owner, minlength=len(idx))
            for i, v in zip(idx, (total / count).tolist()):
                result[i] = v
    return result


def corpus_loss(model, examples, pad_id):
    nll = sentence_nll(model, examples, pad_id)
    n = [len(s) - p for s, p in examples]
    return sum(a * b for a, b in zip(nll, n)) / sum(n)


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from translate import MODELS

    # Báo hết VRAM thay vì âm thầm tràn sang RAM (rất chậm) trên Windows.
    torch.cuda.set_per_process_memory_fraction(0.86)
    path = MODELS["gemmax2-2b"]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": 0})
    return tok, model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, help="mặc định data/train.mtet.jsonl, hoặc train.cpo.jsonl với --cpo")
    p.add_argument("--val", type=Path)
    p.add_argument("--dev", type=Path, default=DATA / "dev.flores.jsonl", help="dùng để chọn checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-pairs", type=int)
    p.add_argument("--eval-pairs", type=int, default=300)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=8, help="số câu mỗi lần forward, chỉ ảnh hưởng VRAM")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpo", action="store_true", help="E3: train bằng CPO trên cặp chosen/rejected")
    p.add_argument("--beta", type=float, default=0.1, help="CPO: độ dốc của preference loss")
    p.add_argument("--pref-weight", type=float, default=1.0, help="CPO: 0 = chỉ SFT trên chosen")
    p.add_argument("--save-steps", action="store_true", help="giữ adapter ở mọi lần đánh giá")
    p.add_argument("--resume", action="store_true", help="chạy tiếp từ lần đánh giá gần nhất")
    args = p.parse_args()
    for split in ("train", "val"):
        if getattr(args, split) is None:
            setattr(args, split, DATA / f"{split}.{'cpo' if args.cpo else 'mtet'}.jsonl")
    state_path = args.out / "state.pt"
    if (args.out / "log.jsonl").exists() and not args.resume:
        p.error(f"{args.out} đã có kết quả: thêm --resume hoặc chọn thư mục khác")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    set_seed(args.seed)
    tok, model = load_base()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    prepare, make_batches = (encode_pairs, pair_batches) if args.cpo else (encode, batches)
    train = prepare(tok, read_jsonl(args.train)[: args.train_pairs])
    val = prepare(tok, read_jsonl(args.val)[: args.eval_pairs])
    dev = encode(tok, read_jsonl(args.dev)[: args.eval_pairs])
    rng = random.Random(args.seed)
    plan = [b for _ in range(args.epochs) for b in make_batches(train, args.batch_size, rng)]
    warm = max(1, int(len(plan) * args.warmup))
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, len(plan) - warm)))))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(train)} mẫu, {len(plan)} bước, {sum(x.numel() for x in params) / 1e6:.1f}M tham số LoRA")

    best, best_step, done, seen, recent = float("inf"), 0, 0, 0, []
    start = time.perf_counter()
    config = {k: str(v) for k, v in vars(args).items() if k not in ("out", "resume", "micro_batch")}
    if args.resume and state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise SystemExit("Tham số khác với lần chạy trước, không thể --resume")
        with torch.no_grad():
            for x, y in zip(params, state["params"], strict=True):
                x.copy_(y)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        best, best_step, done, seen = (state[k] for k in ("best", "best_step", "step", "seen"))
        start -= state["seconds"]
        print(f"Chạy tiếp từ bước {done}/{len(plan)}")
    log = open(args.out / "log.jsonl", "a" if done else "w", encoding="utf-8", newline="\n")

    def save_state(step):
        """Ghi ra file tạm rồi đổi tên, để bị ngắt giữa chừng không hỏng checkpoint."""
        tmp = state_path.with_suffix(".tmp")
        torch.save({"config": config, "step": step, "best": best, "best_step": best_step, "seen": seen,
                    "seconds": time.perf_counter() - start, "params": [x.detach().cpu() for x in params],
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, tmp)
        tmp.replace(state_path)

    def evaluate(step):
        nonlocal best, best_step
        model.eval()
        row = {"step": step,
               **(pair_metrics(model, val, tok.pad_token_id, args.beta) if args.cpo
                  else {"val": round(corpus_loss(model, val, tok.pad_token_id), 4)}),
               "dev": round(corpus_loss(model, dev, tok.pad_token_id), 4),
               "train": round(sum(recent) / len(recent), 4) if recent else None,
               "minutes": round((time.perf_counter() - start) / 60, 2),
               "examples_per_s": round(seen / (time.perf_counter() - start), 2),
               "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        model.train()
        recent.clear()
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(row, flush=True)
        if step and row["dev"] < best:
            best, best_step = row["dev"], step
            model.save_pretrained(args.out / "best")
        if step:
            if args.save_steps:
                model.save_pretrained(args.out / f"step-{step}")
            save_state(step)
        torch.cuda.empty_cache()

    if not done:
        evaluate(0)
    model.train()  # from_pretrained trả về chế độ eval: khi đó gradient checkpointing bị tắt, tràn VRAM
    for step, idx in enumerate(plan[done:], done + 1):
        if args.cpo:
            loss = backward_cpo(model, train, idx, tok.pad_token_id, args.micro_batch, args.beta, args.pref_weight)
        else:
            loss = backward_batch(model, train, idx, tok.pad_token_id, args.micro_batch)
        if not math.isfinite(loss):
            raise SystemExit(f"loss không hữu hạn ở bước {step}")
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        recent.append(loss)
        seen += len(idx)
        if step % args.eval_every == 0 or step == len(plan):
            evaluate(step)
    log.close()
    model.save_pretrained(args.out / "last")
    meta = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "steps": len(plan), "examples": len(train), "best_step": best_step, "best_dev_loss": best,
            "minutes": round((time.perf_counter() - start) / 60, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "gpu": torch.cuda.get_device_name(0)}
    (args.out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
