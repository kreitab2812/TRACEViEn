"""Huấn luyện Transformer dịch Anh–Việt from scratch (teacher forcing, autoregressive).

Ví dụ:
  python -m mt.train --data data_mt --out runs/vanilla --arch vanilla
  python -m mt.train --data data_mt --out runs/modern  --arch modern
"""

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from .data import PAD, build_examples, collate, load_spm, make_batches, read_pairs
from .model import PRESETS, ModelConfig, Transformer


def learning_rate(step, peak, warmup):
    """Tăng tuyến tính trong warmup bước đầu, sau đó giảm theo 1/sqrt(step)."""
    return peak * min(step / warmup, math.sqrt(warmup / step))


@torch.inference_mode()
def validation_loss(model, examples, batches, device):
    model.eval()
    total, tokens = 0.0, 0
    for indices in batches:
        src, tgt_in, tgt_out = collate(examples, indices, device)
        logits = model(src, tgt_in)
        total += F.cross_entropy(logits.flatten(0, 1).float(), tgt_out.flatten(),
                                 ignore_index=PAD, reduction="sum").item()
        tokens += (tgt_out != PAD).sum().item()
    model.train()
    return total / tokens


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data_mt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arch", choices=sorted(PRESETS), default="vanilla")
    parser.add_argument("--direction", choices=("en-vi", "vi-en", "both"), default="both")
    parser.add_argument("--resume", action="store_true", help="chạy tiếp từ <out>/last.pt")
    model = parser.add_argument_group("mô hình (mặc định: cỡ base; để trống thì theo --arch)")
    model.add_argument("--d-model", type=int, default=512)
    model.add_argument("--n-heads", type=int, default=8)
    model.add_argument("--enc-layers", type=int, default=6)
    model.add_argument("--dec-layers", type=int, default=6)
    model.add_argument("--d-ff", type=int, default=2048)
    model.add_argument("--dropout", type=float, default=0.1)
    model.add_argument("--norm", choices=("layernorm", "rmsnorm"))
    model.add_argument("--pos", choices=("sinusoidal", "rope"))
    model.add_argument("--ffn", choices=("relu", "swiglu"))
    model.add_argument("--pre-norm", action=argparse.BooleanOptionalAction)
    model.add_argument("--max-len", type=int, default=256, help="số token tối đa mỗi câu")
    optim = parser.add_argument_group("tối ưu")
    optim.add_argument("--max-steps", type=int, default=100_000)
    optim.add_argument("--max-tokens", type=int, default=4096, help="token (kể cả đệm) mỗi batch")
    optim.add_argument("--accum", type=int, default=1, help="số batch gộp cho một lần cập nhật")
    optim.add_argument("--lr", type=float, default=7e-4)
    optim.add_argument("--warmup", type=int, default=4000)
    optim.add_argument("--weight-decay", type=float, default=0.0)
    optim.add_argument("--label-smoothing", type=float, default=0.1)
    optim.add_argument("--clip", type=float, default=1.0)
    optim.add_argument("--amp", action="store_true", help="float16 trên GPU")
    optim.add_argument("--seed", type=int, default=42)
    log = parser.add_argument_group("theo dõi")
    log.add_argument("--log-every", type=int, default=100)
    log.add_argument("--eval-every", type=int, default=2000)
    log.add_argument("--max-train", type=int, help="chỉ đọc bấy nhiêu cặp câu train")
    return parser.parse_args()


def main():
    args = parse_args()
    last = args.out / "last.pt"
    if args.resume != last.exists():
        raise SystemExit("Thiếu last.pt để --resume." if args.resume else
                         f"{last} đã tồn tại. Dùng --resume hoặc chọn --out mới.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        shutil.copyfile(args.data / "spm.model", args.out / "spm.model")
    sp = load_spm(args.out / "spm.model")

    train = build_examples(sp, read_pairs(args.data / "train.jsonl", args.max_train),
                           args.direction, args.max_len)
    valid = build_examples(sp, read_pairs(args.data / "valid.jsonl"), args.direction, args.max_len)
    lengths = [max(len(s), len(t) + 1) for s, t in train]
    valid_batches = make_batches([max(len(s), len(t) + 1) for s, t in valid], args.max_tokens,
                                 random.Random(0))

    cfg = ModelConfig.preset(
        args.arch, sp.get_piece_size(), d_model=args.d_model, n_heads=args.n_heads,
        enc_layers=args.enc_layers, dec_layers=args.dec_layers, d_ff=args.d_ff,
        dropout=args.dropout, norm=args.norm, pos=args.pos, ffn=args.ffn,
        pre_norm=args.pre_norm, max_len=args.max_len + 8)
    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9,
                                  weight_decay=args.weight_decay)
    use_amp = args.amp and device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=use_amp)
    step, best, history = 0, float("inf"), []
    if args.resume:
        state = torch.load(last, map_location=device, weights_only=True)
        if state["config"] != cfg.to_dict():
            raise SystemExit("Cấu hình mô hình khác với checkpoint đang resume.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, history = state["step"], state["best"], state["history"]
    print(f"{args.arch}: {model.num_parameters() / 1e6:.1f}M tham số, {len(train)} ví dụ train, "
          f"{len(valid)} ví dụ valid, thiết bị {device}", flush=True)

    def save(name):
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        config=cfg.to_dict(), step=step, best=best, history=history,
                        max_len=args.max_len, direction=args.direction), args.out / name)
        report = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                      config=cfg.to_dict(), parameters=model.num_parameters(), device=device,
                      gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                      train_examples=len(train), step=step, best_valid_loss=best, history=history)
        (args.out / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")

    rng = random.Random(args.seed + step)
    model.train()
    start, running, seen_tokens, micro = perf_counter(), 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    while step < args.max_steps:
        for indices in make_batches(lengths, args.max_tokens, rng):
            src, tgt_in, tgt_out = collate(train, indices, device)
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                logits = model(src, tgt_in)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), tgt_out.flatten(),
                                   ignore_index=PAD, label_smoothing=args.label_smoothing)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss không hữu hạn ở bước {step + 1}.")
            scaler.scale(loss / args.accum).backward()
            running += loss.item()
            seen_tokens += (tgt_out != PAD).sum().item()
            micro += 1
            if micro % args.accum:
                continue
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, args.lr, args.warmup)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if step % args.log_every == 0:
                elapsed = perf_counter() - start
                print(f"bước {step}: loss {running / (args.log_every * args.accum):.4f}, "
                      f"lr {optimizer.param_groups[0]['lr']:.2e}, "
                      f"{seen_tokens / elapsed:.0f} token/s", flush=True)
                start, running, seen_tokens = perf_counter(), 0.0, 0
            if step % args.eval_every == 0 or step == args.max_steps:
                loss_valid = validation_loss(model, valid, valid_batches, device)
                history.append(dict(step=step, valid_loss=loss_valid))
                print(f"bước {step}: valid loss {loss_valid:.4f}, ppl {math.exp(loss_valid):.2f}",
                      flush=True)
                if loss_valid < best:
                    best = loss_valid
                    save("best.pt")
                save("last.pt")
                start = perf_counter()
                seen_tokens = 0
            if step >= args.max_steps:
                break


if __name__ == "__main__":
    main()
