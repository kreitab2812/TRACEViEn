"""Demo trên máy: dịch bằng GemmaX2 (gốc, SFT, CPO) và xem diffusion với AR sinh từng bước.

  .venv-e4/Scripts/python.exe demo.py        rồi mở http://localhost:8765

Chỉ nghe trên máy này (127.0.0.1). Mỗi lúc chỉ giữ một nhóm model trong VRAM; đổi trang thì mất vài giây để nạp.
"""
import argparse
import csv
import gc
import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from common import DIRECTIONS, ROOT, gemmax_prompt

SYSTEMS = {
    "goc": ("GemmaX2 gốc", None),
    "sft": ("SFT trên bản dịch được chọn", ROOT / "runs" / "e3-sft-chosen" / "step-200"),
    "cpo": ("CPO", ROOT / "runs" / "e3-cpo-lr1e4" / "step-200"),
}
E5_ADAPTERS = {"ar": ROOT / "runs" / "e5-ar" / "step-1056", "diffusion": ROOT / "runs" / "e5-diffusion" / "step-1584"}
RESULTS = [
    ("e1", "gemmax2-2b", "GemmaX2 gốc"), ("e1", "hunyuan-7b-4bit", "Hunyuan-MT-7B, 4-bit"),
    ("e2", "gemmax2-2b-e2-mtet", "SFT, 20.000 cặp MTet"), ("e2", "gemmax2-2b-e2-human", "SFT, 2.685 cặp người dịch"),
    ("e3", "gemmax2-2b-e3-sft-chosen", "SFT trên bản dịch được chọn"), ("e3", "gemmax2-2b-e3-cpo", "CPO"),
    ("e5", "e5-ar", "AR 1,5 tỉ tham số"), ("e5", "e5-diffusion", "Diffusion 1,5 tỉ tham số"),
]
MAX_CHARS = 1500


def has(module):
    return importlib.util.find_spec(module) is not None


class Models:
    """Giữ một nhóm model trong VRAM. Mọi lời gọi đi qua cùng một khóa vì chỉ có một GPU."""

    def __init__(self):
        self.lock, self.kind, self.data, self.warm = threading.Lock(), None, {}, set()

    def use(self, kind):
        import torch

        if self.kind == kind:
            return self.data
        self.data, self.kind = {}, None
        self.warm.clear()
        gc.collect()
        torch.cuda.empty_cache()
        self.data = self.load_gemma() if kind == "gemma" else self.load_e5()
        self.kind = kind
        return self.data

    def load_gemma(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        import fa4
        from translate import MODELS

        fa4.register_sdpa_eff()
        if has("flash_attn"):
            fa4.register()
        tok = AutoTokenizer.from_pretrained(MODELS["gemmax2-2b"], padding_side="left")
        base = AutoModelForCausalLM.from_pretrained(
            MODELS["gemmax2-2b"], dtype=torch.bfloat16, attn_implementation="eager", device_map={"": 0})
        model = base
        for name, (_, path) in SYSTEMS.items():
            if path and path.exists():
                if model is base:
                    from peft import PeftModel
                    model = PeftModel.from_pretrained(base, path, adapter_name=name)
                else:
                    model.load_adapter(path, adapter_name=name)
        return {"tok": tok, "base": base, "model": model.eval()}

    def load_e5(self):
        import e5

        out = {}
        for kind, path in E5_ADAPTERS.items():
            out["tok"], out[kind] = e5.load(kind, path if path.exists() else None)
        return out

    def translate(self, text, direction, systems, attn):
        """Dịch từng dòng; mỗi hệ trả về bản dịch, thời gian và số token."""
        import torch

        with self.lock:
            m = self.use("gemma")
            tok, base, model = m["tok"], m["base"], m["model"]
            base.set_attn_implementation(attn)
            lines = [" ".join(x.split()) for x in text.splitlines()]
            prompts = [gemmax_prompt(x, direction) for x in lines if x]

            def run(name, prompts, new):
                if SYSTEMS[name][1]:
                    model.set_adapter(name)
                enc = tok(prompts, return_tensors="pt", padding=True, return_token_type_ids=False).to("cuda")
                start = time.perf_counter()
                with torch.inference_mode():
                    if SYSTEMS[name][1] or model is base:
                        out = model.generate(**enc, max_new_tokens=new, do_sample=False)
                    else:
                        with model.disable_adapter():
                            out = model.generate(**enc, max_new_tokens=new, do_sample=False)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                return out[:, enc["input_ids"].shape[1]:], seconds

            results = []
            for name in systems:
                if (name, attn) not in self.warm:  # lần đầu có phần biên dịch, không tính vào thời gian
                    run(name, prompts[:1], 4)
                    if len(prompts) > 1:
                        run(name, prompts, 4)
                    self.warm.add((name, attn))
                out, seconds = run(name, prompts, 384)
                done = iter(" ".join(x.split()) for x in tok.batch_decode(out, skip_special_tokens=True))
                results.append({"id": name, "name": SYSTEMS[name][0], "text": "\n".join(next(done) if x else "" for x in lines),
                                "ms": round(seconds * 1000), "tokens": int((out != tok.pad_token_id).sum())})
            return results

    def race(self, text, direction, threshold):
        """Chạy AR và diffusion trên cùng câu, ghi lại trạng thái sau từng bước kèm thời điểm thật."""
        import torch

        import e5

        with self.lock:
            m = self.use("e5")
            tok, ids = m["tok"], e5.prompt_ids(m["tok"], " ".join(text.split()), direction)
            out = {}
            for kind in ("ar", "diffusion"):
                model = m[kind]
                if kind not in self.warm:
                    e5.translate(kind, model, ids, max_new=32)
                    self.warm.add(kind)
                times, states, answer = [], [], {}
                start = 0.0

                def watch(module, args, kwargs, times=times, states=states, answer=answer, kind=kind):
                    times.append((time.perf_counter() - start) * 1000)
                    if kind != "diffusion":
                        return
                    # Mỗi lần gọi nhận khối cuối; ghép vào phần trả lời theo vị trí tuyệt đối.
                    x, past = kwargs["input_ids"][0].tolist(), kwargs.get("past_key_values")
                    offset = past.get_seq_length() if past is not None else 0
                    for i, t in enumerate(x):
                        if offset + i >= len(ids):
                            answer[offset + i - len(ids)] = t
                    states.append([answer[i] for i in sorted(answer)])

                hook = model.model.register_forward_pre_hook(watch, with_kwargs=True)
                try:
                    start = time.perf_counter()
                    tokens, steps = e5.translate(kind, model, ids, threshold=threshold)
                    torch.cuda.synchronize()
                    total = (time.perf_counter() - start) * 1000
                finally:
                    hook.remove()
                frames = ([tokens[:i] for i in range(len(times))] if kind == "ar" else states) + [tokens]
                out[kind] = {"ms": round(total), "steps": steps, "tokens": len(tokens),
                             "frames": [{"t": round(t), "parts": pieces(tok, f)} for t, f in zip(times + [total], frames)]}
            return out


def pieces(tok, tokens):
    """Chuỗi token -> các đoạn chữ liền nhau và số ô còn che. Bỏ mọi thứ sau token kết thúc."""
    from e5 import EOS
    from e5_train import MASK

    out, run = [], []
    for t in tokens:
        if t == EOS:
            break
        if t == MASK:
            if run:
                out.append(tok.decode(run, skip_special_tokens=True))
                run = []
            if out and isinstance(out[-1], int):
                out[-1] += 1
            else:
                out.append(1)
        else:
            run.append(t)
    return out + ([tok.decode(run, skip_special_tokens=True)] if run else [])


def info():
    from translate import MODELS

    table = []
    for exp, file, name in RESULTS:
        path = ROOT / "results" / f"{exp}_flores.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = {r["file"]: r for r in csv.DictReader(f)}
        row = {"exp": exp.upper(), "name": name}
        for d in DIRECTIONS:
            r = rows.get(f"{file}.test.flores.{d}.jsonl")
            row[d] = [r[k] for k in ("spBLEU", "chrF++", "COMET")] if r else None
        table.append(row)
    attention = [("eager", "eager (mặc định)"), ("sdpa_eff", "SDPA nhanh")]
    if has("flash_attn"):
        attention.append(("fa4", "FlashAttention-4"))
    e5_ready = has("einops") and (ROOT / "models" / "Fast_dLLM_v2_1.5B").exists() and (ROOT / "models" / "Qwen2.5-1.5B-Instruct").exists()
    return {"systems": [{"id": k, "name": n, "ok": p is None or p.exists()} for k, (n, p) in SYSTEMS.items()],
            "attention": attention, "gemma": (ROOT / "models" / MODELS["gemmax2-2b"]).exists(), "e5": e5_ready,
            "e5_tuned": all(p.exists() for p in E5_ADAPTERS.values()), "results": table, "max_chars": MAX_CHARS}


MODELS_IN_USE = Models()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (ROOT / "demo.html").read_bytes(), "text/html")
        elif self.path == "/api/info":
            self.reply(200, info())
        else:
            self.reply(404, {"error": "Không có trang này"})

    def do_POST(self):
        # Bắt buộc JSON để trang web khác không gọi lén được vào demo.
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Cần gửi JSON"})
        try:
            q = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000)))
            text, direction = str(q["text"]).strip(), q["direction"]
            if not text:
                return self.reply(400, {"error": "Hãy nhập câu cần dịch."})
            if len(text) > MAX_CHARS:
                return self.reply(400, {"error": f"Tối đa {MAX_CHARS} ký tự mỗi lần."})
            if direction not in DIRECTIONS:
                return self.reply(400, {"error": "Chiều dịch không hợp lệ."})
            ready = info()
            if self.path == "/api/translate":
                systems = [s["id"] for s in ready["systems"] if s["ok"] and s["id"] in q["systems"]]
                if not systems or q["attn"] not in dict(ready["attention"]):
                    return self.reply(400, {"error": "Hãy chọn ít nhất một model."})
                self.reply(200, {"results": MODELS_IN_USE.translate(text, direction, systems, q["attn"])})
            elif self.path == "/api/race":
                if not ready["e5"]:
                    return self.reply(400, {"error": "Chưa có model E5 trong models/."})
                self.reply(200, MODELS_IN_USE.race(text, direction, min(1.0, max(0.0, float(q["threshold"])))))
            else:
                self.reply(404, {"error": "Không có chức năng này"})
        except (KeyError, ValueError, TypeError) as e:
            self.reply(400, {"error": f"Yêu cầu không hợp lệ: {e}"})
        except Exception as e:  # báo lên giao diện thay vì ngắt kết nối
            import traceback
            traceback.print_exc()
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *_):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    print(f"Mở http://localhost:{args.port} (Ctrl+C để dừng)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
