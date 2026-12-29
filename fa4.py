"""Ghép FlashAttention-4 (flash-attn-4, bản beta) vào GemmaX2, chạy được cả trên Windows.

Dùng: fa4.register() rồi nạp model với attn_implementation="fa4". Giữ đúng softcap của Gemma 2.

Gói này import hai thứ không có trên Windows dù attention không cần tới:
- fcntl: khóa file cho bộ nhớ đệm biên dịch. Thay bằng khóa rỗng, nên chỉ chạy MỘT tiến trình cùng lúc.
- triton: chỉ dùng cho autotuner. Thay bằng module rỗng trong lúc import rồi gỡ ra.
"""
import sys
import types


def load():
    """Trả về (flash_attn_func, flash_attn_varlen_func)."""
    stubs = {}
    if sys.platform == "win32":
        import torch
        torch.cuda.init()  # PyTorch dò triton lúc khởi tạo CUDA, phải xong trước khi đặt module rỗng
        if "fcntl" not in sys.modules:
            lock = types.ModuleType("fcntl")
            lock.LOCK_SH, lock.LOCK_EX, lock.LOCK_NB, lock.LOCK_UN = 1, 2, 4, 8
            lock.flock = lambda fd, op: None
            sys.modules["fcntl"] = lock
        if "triton" not in sys.modules:
            stubs = {n: types.ModuleType(n) for n in ("triton", "triton.runtime", "triton.runtime.cache")}
            stubs["triton"].runtime = stubs["triton.runtime"]
            stubs["triton.runtime"].cache = stubs["triton.runtime.cache"]
            stubs["triton.runtime.cache"].FileCacheManager = object
            stubs["triton"].__path__ = stubs["triton.runtime"].__path__ = []
            sys.modules.update(stubs)
    try:
        from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
    finally:
        for n in stubs:
            sys.modules.pop(n, None)
    return flash_attn_func, flash_attn_varlen_func


def register_sdpa_eff():
    """Đăng ký "sdpa_eff": SDPA ép dùng nhân tiết kiệm bộ nhớ của PyTorch.

    "sdpa" của Transformers bật enable_gqa khi không có mask; nhân tiết kiệm bộ nhớ không hỗ trợ GQA, còn bản
    PyTorch cho Windows không có nhân flash, nên nó rơi về nhân math (chậm, tốn VRAM). Ở đây lặp KV trước để tránh.
    Giống "sdpa", loại này bỏ qua softcap.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from transformers.modeling_utils import AttentionInterface

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        k, v = (x.repeat_interleave(module.num_key_value_groups, 1) for x in (key, value))
        if attention_mask is not None:
            attention_mask = attention_mask[:, :, :, : k.shape[-2]]
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                query, k, v, attn_mask=attention_mask, dropout_p=dropout, scale=scaling,
                is_causal=attention_mask is None and query.shape[2] > 1)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("sdpa_eff", attention)
    AttentionMaskInterface.register("sdpa_eff", sdpa_mask)


def register():
    """Đăng ký "fa4" với Transformers (AttentionInterface)."""
    import torch
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask
    from transformers.modeling_utils import AttentionInterface

    dense, varlen = load()
    last = {"mask": None}  # mọi lớp trong một lần forward dùng chung mask, chỉ tính vị trí thật một lần

    def layout(mask):
        if last["mask"] is not mask:
            lens = mask.sum(1)
            offsets = torch.zeros(len(lens) + 1, dtype=torch.int32, device=mask.device)
            offsets[1:] = lens.cumsum(0)
            last.update(mask=mask, idx=mask.flatten().nonzero().flatten(), offsets=offsets, longest=int(lens.max()))
        return last["idx"], last["offsets"], last["longest"]

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs):
        q, k, v = (x.transpose(1, 2) for x in (query, key, value))  # (batch, dài, đầu, chiều); FA4 tự xử lý nhóm KV
        batch, nq, nk = q.shape[0], q.shape[1], k.shape[1]
        window = kwargs.get("sliding_window")
        if dropout or (window and nk > window):
            raise NotImplementedError("fa4: chưa hỗ trợ dropout hoặc ngữ cảnh dài hơn cửa sổ trượt")
        opts = dict(causal=nq > 1, softmax_scale=scaling, softcap=softcap or 0.0)
        if attention_mask is None:
            out = dense(q, k, v, **opts)
            return out[0] if isinstance(out, tuple) else out, None
        # Batch có đệm: bỏ token đệm, gói các câu nối tiếp nhau rồi trả về vị trí cũ.
        if nq not in (1, nk):
            raise NotImplementedError("fa4: batch có đệm chỉ hỗ trợ prefill hoặc sinh từng token")
        idx, offsets, longest = layout(attention_mask)
        k, v = k.flatten(0, 1)[idx], v.flatten(0, 1)[idx]
        if nq == 1:
            q_offsets, packed = torch.arange(batch + 1, dtype=torch.int32, device=q.device), q.flatten(0, 1)
        else:
            q_offsets, packed = offsets, q.flatten(0, 1)[idx]
        out = varlen(packed, k, v, cu_seqlens_q=q_offsets, cu_seqlens_k=offsets,
                     max_seqlen_q=1 if nq == 1 else longest, max_seqlen_k=longest, **opts)
        out = out[0] if isinstance(out, tuple) else out
        if nq == 1:
            return out.view(batch, 1, *out.shape[1:]), None
        full = out.new_zeros(batch * nq, *out.shape[1:])
        full[idx] = out
        return full.view(batch, nq, *out.shape[1:]), None

    AttentionInterface.register("fa4", attention)
    AttentionMaskInterface.register("fa4", flash_attention_mask)
