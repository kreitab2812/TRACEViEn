"""Transformer encoder–decoder với hai cấu hình: vanilla (2017) và modern.

Mỗi thành phần hiện đại bật/tắt riêng để làm ablation:
  pre_norm  chuẩn hóa trước mỗi khối con thay vì sau
  norm      layernorm | rmsnorm
  pos       sinusoidal (cộng vào embedding) | rope (xoay query/key trong self-attention)
  ffn       relu | swiglu
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

PRESETS = {
    "vanilla": dict(pre_norm=False, norm="layernorm", pos="sinusoidal", ffn="relu"),
    "modern": dict(pre_norm=True, norm="rmsnorm", pos="rope", ffn="swiglu"),
}


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    pre_norm: bool = False
    norm: str = "layernorm"
    pos: str = "sinusoidal"
    ffn: str = "relu"
    max_len: int = 1024
    pad_id: int = 0

    @classmethod
    def preset(cls, arch, vocab_size, **overrides):
        values = dict(PRESETS[arch])
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(vocab_size=vocab_size, **values)

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def make_norm(cfg):
    return RMSNorm(cfg.d_model) if cfg.norm == "rmsnorm" else nn.LayerNorm(cfg.d_model)


def sinusoidal(max_len, dim):
    position = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    table = torch.zeros(max_len, dim)
    table[:, 0::2] = torch.sin(position * div)
    table[:, 1::2] = torch.cos(position * div)
    return table


def rope_table(max_len, dim):
    """Góc xoay cho từng vị trí và từng cặp chiều; trả về (cos, sin) cỡ (max_len, dim/2)."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Xoay từng cặp chiều của x (..., T, D) theo vị trí; tích q·k khi đó chỉ phụ thuộc khoảng cách."""
    length = x.size(-2)
    cos, sin = cos[:length].to(x.dtype), sin[:length].to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg, rope=False):
        super().__init__()
        if cfg.d_model % cfg.n_heads or (rope and (cfg.d_model // cfg.n_heads) % 2):
            raise ValueError("d_model phải chia hết cho n_heads; RoPE cần số chiều mỗi head chẵn.")
        self.heads, self.dropout, self.rope = cfg.n_heads, cfg.dropout, rope
        self.q = nn.Linear(cfg.d_model, cfg.d_model)
        self.k = nn.Linear(cfg.d_model, cfg.d_model)
        self.v = nn.Linear(cfg.d_model, cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        if rope:
            cos, sin = rope_table(cfg.max_len, cfg.d_model // cfg.n_heads)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def split(self, x):
        return x.view(x.size(0), x.size(1), self.heads, -1).transpose(1, 2)

    def forward(self, x, memory=None, mask=None):
        """mask kiểu bool, True là được nhìn; cỡ phát sóng được tới (B, heads, T, S)."""
        source = x if memory is None else memory
        q, k, v = self.split(self.q(x)), self.split(self.k(source)), self.split(self.v(source))
        if self.rope:
            q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos, self.sin)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(x.shape))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.swiglu = cfg.ffn == "swiglu"
        # SwiGLU có ba ma trận; thu nhỏ lớp ẩn còn 2/3 để số tham số ngang với ReLU.
        hidden = int(2 * cfg.d_ff / 3) if self.swiglu else cfg.d_ff
        self.up = nn.Linear(cfg.d_model, hidden)
        self.gate = nn.Linear(cfg.d_model, hidden) if self.swiglu else None
        self.down = nn.Linear(hidden, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        hidden = F.silu(self.gate(x)) * self.up(x) if self.swiglu else F.relu(self.up(x))
        return self.down(self.drop(hidden))


class Layer(nn.Module):
    """Một tầng encoder (cross=False) hoặc decoder (cross=True)."""

    def __init__(self, cfg, cross):
        super().__init__()
        self.pre_norm = cfg.pre_norm
        self.self_attn = Attention(cfg, rope=cfg.pos == "rope")
        self.cross_attn = Attention(cfg) if cross else None
        self.ffn = FeedForward(cfg)
        self.norms = nn.ModuleList(make_norm(cfg) for _ in range(3 if cross else 2))
        self.drop = nn.Dropout(cfg.dropout)

    def block(self, x, norm, fn):
        if self.pre_norm:
            return x + self.drop(fn(norm(x)))
        return norm(x + self.drop(fn(x)))

    def forward(self, x, self_mask, memory=None, memory_mask=None):
        x = self.block(x, self.norms[0], lambda h: self.self_attn(h, mask=self_mask))
        if self.cross_attn is not None:
            x = self.block(x, self.norms[1],
                           lambda h: self.cross_attn(h, memory=memory, mask=memory_mask))
        return self.block(x, self.norms[-1], self.ffn)


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Từ vựng chung hai ngôn ngữ: dùng chung embedding nguồn, đích và ma trận đầu ra.
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.scale = math.sqrt(cfg.d_model)
        if cfg.pos == "sinusoidal":
            self.register_buffer("positions", sinusoidal(cfg.max_len, cfg.d_model),
                                 persistent=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.encoder = nn.ModuleList(Layer(cfg, cross=False) for _ in range(cfg.enc_layers))
        self.decoder = nn.ModuleList(Layer(cfg, cross=True) for _ in range(cfg.dec_layers))
        self.enc_norm = make_norm(cfg) if cfg.pre_norm else nn.Identity()
        self.dec_norm = make_norm(cfg) if cfg.pre_norm else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.embed.weight, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[self.cfg.pad_id].zero_()

    def embed_tokens(self, ids):
        if ids.size(1) > self.cfg.max_len:
            raise ValueError(f"Chuỗi dài {ids.size(1)} vượt max_len={self.cfg.max_len}.")
        x = self.embed(ids) * self.scale
        if self.cfg.pos == "sinusoidal":
            x = x + self.positions[:ids.size(1)]
        return self.drop(x)

    def encode(self, src):
        mask = (src != self.cfg.pad_id)[:, None, None, :]
        x = self.embed_tokens(src)
        for layer in self.encoder:
            x = layer(x, mask)
        return self.enc_norm(x), mask

    def decode(self, tgt_in, memory, memory_mask):
        length = tgt_in.size(1)
        causal = torch.ones(length, length, dtype=torch.bool, device=tgt_in.device).tril()
        mask = causal[None, None] & (tgt_in != self.cfg.pad_id)[:, None, None, :]
        x = self.embed_tokens(tgt_in)
        for layer in self.decoder:
            x = layer(x, mask, memory, memory_mask)
        return F.linear(self.dec_norm(x), self.embed.weight)

    def forward(self, src, tgt_in):
        memory, memory_mask = self.encode(src)
        return self.decode(tgt_in, memory, memory_mask)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())
