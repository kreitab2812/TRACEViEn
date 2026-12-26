"""Beam search và lớp Translator nạp checkpoint để dịch.

Ví dụ: python -m mt.decode runs/vanilla en-vi "How are you today?"
"""

import argparse
from pathlib import Path

import torch

from .data import BOS, DIRECTIONS, EOS, PAD, encode_source, load_spm, pad
from .model import ModelConfig, Transformer


@torch.inference_mode()
def beam_search(model, src, beam=4, max_new=None, alpha=1.0):
    """Trả về danh sách ids (không gồm BOS/EOS) cho từng câu trong batch.

    Bản đơn giản: mỗi bước chạy lại decoder trên cả tiền tố (chưa có cache key/value).
    Điểm cuối cùng chia cho (độ dài ** alpha) để không thiên vị câu ngắn.
    """
    batch = src.size(0)
    max_new = max_new or int(src.size(1) * 1.5) + 10
    memory, memory_mask = model.encode(src)
    memory = memory.repeat_interleave(beam, 0)
    memory_mask = memory_mask.repeat_interleave(beam, 0)
    ys = torch.full((batch * beam, 1), BOS, dtype=torch.long, device=src.device)
    scores = torch.zeros(batch, beam, device=src.device)
    scores[:, 1:] = float("-inf")  # ban đầu mọi beam giống nhau, chỉ giữ một
    scores = scores.view(-1)
    finished = torch.zeros(batch * beam, dtype=torch.bool, device=src.device)
    offsets = (torch.arange(batch, device=src.device) * beam)[:, None]
    for _ in range(min(max_new, model.cfg.max_len - 1)):
        logp = model.decode(ys, memory, memory_mask)[:, -1].float().log_softmax(-1)
        # Beam đã xong chỉ được nối PAD với chi phí 0 để giữ nguyên điểm.
        logp[finished] = float("-inf")
        logp[finished, PAD] = 0.0
        vocab = logp.size(-1)
        scores, flat = (scores[:, None] + logp).view(batch, beam * vocab).topk(beam, dim=-1)
        parent = (offsets + flat.div(vocab, rounding_mode="floor")).view(-1)
        token = (flat % vocab).view(-1)
        ys = torch.cat([ys[parent], token[:, None]], dim=1)
        finished = finished[parent] | (token == EOS)
        scores = scores.view(-1)
        if finished.all():
            break
    lengths = (ys[:, 1:] != PAD).sum(1).clamp(min=1)
    best = (scores / lengths.float() ** alpha).view(batch, beam).argmax(1)
    chosen = ys[offsets.view(-1) + best, 1:].tolist()
    return [[t for t in row if t not in (PAD, EOS)] for row in chosen]


def load_checkpoint(directory, device=None, name="best.pt"):
    directory = Path(directory)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(directory / name, map_location=device, weights_only=True)
    model = Transformer(ModelConfig(**state["config"])).to(device).eval()
    model.load_state_dict(state["model"])
    return model, load_spm(directory / "spm.model"), state


class Translator:
    def __init__(self, directory, device=None, name="best.pt"):
        self.model, self.sp, self.state = load_checkpoint(directory, device, name)
        self.device = next(self.model.parameters()).device
        self.max_src = self.state.get("max_len", 256)

    def translate(self, texts, tgt_lang, beam=4, batch_size=32, alpha=1.0):
        encoded = [encode_source(self.sp, text, tgt_lang, self.max_src) for text in texts]
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
        outputs = [None] * len(texts)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            src = pad([encoded[i] for i in indices], self.device)
            for i, ids in zip(indices, beam_search(self.model, src, beam=beam, alpha=alpha)):
                outputs[i] = self.sp.decode(ids)
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("direction", choices=sorted(DIRECTIONS))
    parser.add_argument("text", nargs="+")
    parser.add_argument("--beam", type=int, default=4)
    args = parser.parse_args()
    translator = Translator(args.checkpoint)
    for line in translator.translate(args.text, DIRECTIONS[args.direction][1], beam=args.beam):
        print(line)


if __name__ == "__main__":
    main()
