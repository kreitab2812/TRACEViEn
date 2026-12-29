"""E4: đo latency, throughput và VRAM của các loại attention trên cùng model, cùng input.

  python bench_attention.py --rounds 7            # cần môi trường có flash-attn-4 (README, mục E4)

Ba nhóm phép đo:
  op       riêng phép attention, kích thước như một lớp GemmaX2 (8 đầu, 4 nhóm KV, chiều 256)
  prefill  GemmaX2 đọc một đoạn dài N token (batch 1)
  dich     GemmaX2 dịch câu FLORES, số token sinh ra cố định để mọi loại attention làm cùng lượng việc

Chống nhiễu: nạp model một lần, mỗi vòng chạy đủ mọi loại rồi đảo thứ tự ở vòng sau. Bỏ vòng khởi động.
Tỉ lệ so với eager được tính trong từng vòng, rồi lấy trung vị.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from common import DATA, ROOT, gemmax_prompt, read_jsonl

# eager: mặc định cho Gemma 2, có softcap. sdpa: của Transformers. sdpa_eff: SDPA ép nhân tiết kiệm bộ nhớ (xem fa4.py)
KINDS = ("eager", "sdpa", "sdpa_eff", "fa4")


def timed(fn, repeat=1):
    """Trả về (mili giây mỗi lần, MB VRAM tăng thêm lúc cao nhất)."""
    import torch

    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000 / repeat
    return ms, (torch.cuda.max_memory_allocated() - base) / 2**20


def op_cases(lengths):
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gemma2.modeling_gemma2 import eager_attention_forward

    module = SimpleNamespace(num_key_value_groups=2, head_dim=256, training=False, is_causal=True)
    for n in lengths:
        gen = torch.Generator("cuda").manual_seed(n)
        q, k, v = (torch.randn(1, h, n, 256, device="cuda", dtype=torch.bfloat16, generator=gen) for h in (8, 4, 4))
        mask = torch.full((n, n), torch.finfo(torch.bfloat16).min, device="cuda", dtype=torch.bfloat16).triu(1)[None, None]

        def run(kind, q=q, k=k, v=v, mask=mask):
            f = eager_attention_forward if kind == "eager" else ALL_ATTENTION_FUNCTIONS[kind]
            return f(module, q, k, v, mask if kind == "eager" else None, scaling=1 / 16, softcap=50.0)
        yield f"op.n{n}", run, max(3, 20000 // n), {"token": n}


def model_cases(model, tok, args):
    import torch

    rows = read_jsonl(DATA / "test.flores.jsonl")
    text = tok(" ".join(r["en"] for r in rows), return_tensors="pt").input_ids.cuda()

    def use(kind):
        if model.config._attn_implementation != kind:
            model.set_attn_implementation(kind)

    for n in args.prefill:
        ids = text[:, :n]

        def run(kind, ids=ids):
            use(kind)
            model(input_ids=ids, logits_to_keep=1)
        yield f"prefill.n{n}", run, 5 if n <= 512 else 2, {"token": n}

    prompts = [gemmax_prompt(r["en"], "en-vi") for r in rows]
    for name, picks, new in [("dich.batch1", [[i] for i in range(0, 40, 10)], 48), ("dich.batch32", [list(range(32))], 48)]:
        encs = [tok([prompts[i] for i in p], return_tensors="pt", padding=True, return_token_type_ids=False).to("cuda")
                for p in picks]

        def run(kind, encs=encs, new=new):
            use(kind)
            for e in encs:
                out = model.generate(**e, max_new_tokens=new, min_new_tokens=new, do_sample=False)
                assert out.shape[1] == e["input_ids"].shape[1] + new
        yield name, run, 1, {"cau": sum(len(p) for p in picks), "token_moi": new * sum(len(p) for p in picks)}

    ids = text[:, :3000]

    def run(kind):
        use(kind)
        model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=48, min_new_tokens=48, do_sample=False)
    yield "sinh.ngucanh3000", run, 1, {"cau": 1, "token_moi": 48}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--op", type=int, nargs="*", default=[128, 512, 1024, 2048, 4096])
    p.add_argument("--prefill", type=int, nargs="*", default=[64, 256, 1024, 2048, 4000])
    p.add_argument("--kinds", nargs="+", default=KINDS)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "e4_bench.json")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import fa4
    from translate import MODELS

    fa4.register()
    fa4.register_sdpa_eff()
    torch.cuda.set_per_process_memory_fraction(0.9)  # báo hết VRAM thay vì tràn sang RAM
    gpu_log = ROOT / ".cache" / "e4_gpu.csv"
    gpu_log.parent.mkdir(exist_ok=True)
    result = {}

    def measure(cases):
        for name, run, repeat, info in cases:
            ms, mem = {k: [] for k in args.kinds}, {k: [] for k in args.kinds}
            for r in range(-1, args.rounds):  # vòng -1 để khởi động và biên dịch, không tính
                for kind in args.kinds if r % 2 else args.kinds[::-1]:
                    try:
                        a, b = timed(lambda: run(kind), 1 if r < 0 else repeat)
                    except torch.cuda.OutOfMemoryError:
                        a = b = None
                    if r >= 0:
                        ms[kind].append(a)
                        mem[kind].append(b)
            row = result[name] = {**info, "lan_moi_vong": repeat, "loai": {}}
            for kind in args.kinds:
                if None in ms[kind]:
                    row["loai"][kind] = {"het_vram": True}
                    continue
                entry = {"ms": round(median(ms[kind]), 3), "ms_tung_vong": [round(x, 3) for x in ms[kind]],
                         "vram_them_mb": round(max(mem[kind]), 1)}
                if None not in ms["eager"]:
                    ratio = [e / x for e, x in zip(ms["eager"], ms[kind])]
                    entry.update(nhanh_hon_eager=round(median(ratio), 3),
                                 khoang=[round(min(ratio), 3), round(max(ratio), 3)])
                if "token_moi" in info:
                    entry["token_moi_moi_giay"] = round(info["token_moi"] * 1000 / entry["ms"], 1)
                    entry["cau_moi_giay"] = round(info["cau"] * 1000 / entry["ms"], 2)
                row["loai"][kind] = entry
            print(name, {k: (v.get("ms"), v.get("nhanh_hon_eager"), v.get("khoang"), v.get("vram_them_mb"))
                         for k, v in row["loai"].items()}, flush=True)

    with open(gpu_log, "w") as f:
        watch = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                                  "--format=csv,noheader,nounits", "-lms", "500"], stdout=f)
        try:
            with torch.inference_mode():
                measure(op_cases(args.op))
                path = MODELS["gemmax2-2b"]
                tok = AutoTokenizer.from_pretrained(path, padding_side="left")
                model = AutoModelForCausalLM.from_pretrained(
                    path, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": 0}).eval()
                result["model_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
                measure(model_cases(model, tok, args))
        finally:
            watch.terminate()
    gpu = [[float(x) for x in line.split(",")] for line in open(gpu_log) if line.count(",") == 2 and "N/A" not in line]
    if gpu:
        busy = sorted(g[0] for g in gpu if g[1] > 30) or [0]
        result["gpu"] = {"ten": torch.cuda.get_device_name(0), "xung_mhz_p10_p50_p90": [busy[int(len(busy) * q)] for q in (.1, .5, .9)],
                         "nhiet_do_max": max(g[2] for g in gpu)}
    result["moi_truong"] = {"torch": torch.__version__, "vong": args.rounds, "flash_attn_4": "4.0.0b45"}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("->", args.out, result.get("gpu"))


if __name__ == "__main__":
    main()
