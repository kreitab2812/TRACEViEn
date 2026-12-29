"""E5: đo latency của model AR và diffusion (nhiều ngưỡng) trên cùng câu, xen kẽ trong cùng một tiến trình, batch 1."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from common import DATA, DIRECTIONS, ROOT, read_jsonl
from e5 import load, prompt_ids, translate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ar", required=True)
    p.add_argument("--diffusion", required=True)
    p.add_argument("--sentences", type=int, default=30)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.9, 0.7, 0.5, 0.3, 0.0])
    p.add_argument("--out", type=Path, default=ROOT / "results" / "e5_bench.json")
    args = p.parse_args()

    import torch

    tok, ar = load("ar", args.ar)
    _, dif = load("diffusion", args.diffusion)
    systems = {"ar": ("ar", ar, {})} | {f"diffusion@{t}": ("diffusion", dif, {"threshold": t}) for t in args.thresholds}
    names, result = list(systems), {}
    for d in DIRECTIONS:
        prompts = [prompt_ids(tok, r[d[:2]], d) for r in read_jsonl(DATA / "test.flores.jsonl")[:: 1012 // args.sentences][: args.sentences]]
        data = {n: {"ms": [[] for _ in range(args.rounds)], "steps": [], "tokens": []} for n in names}
        for n in names:  # khởi động
            translate(systems[n][0], systems[n][1], prompts[0], **systems[n][2])
        for r in range(args.rounds):
            for i, ids in enumerate(prompts):
                for n in names if (r + i) % 2 else names[::-1]:
                    kind, model, opts = systems[n]
                    torch.cuda.synchronize()
                    start = perf_counter()
                    out, steps = translate(kind, model, ids, **opts)
                    torch.cuda.synchronize()
                    data[n]["ms"][r].append((perf_counter() - start) * 1000)
                    if r == 0:
                        data[n]["steps"].append(steps)
                        data[n]["tokens"].append(len(out))
        result[d] = {n: {"ms_moi_cau": round(median(mean(x) for x in v["ms"]), 1), "ms_tung_vong": [round(mean(x), 1) for x in v["ms"]],
                         "steps_moi_cau": round(mean(v["steps"]), 2), "token_moi_cau": round(mean(v["tokens"]), 2),
                         "token_moi_buoc": round(sum(v["tokens"]) / sum(v["steps"]), 2),
                         "ms_moi_buoc": round(sum(map(sum, v["ms"])) / args.rounds / sum(v["steps"]), 2),
                         "nhanh_hon_ar": round(median(mean(a) / mean(b) for a, b in zip(data["ar"]["ms"], v["ms"])), 3)}
                     for n, v in data.items()}
        print(d, json.dumps(result[d], indent=1), flush=True)
    result["cach_do"] = {"cau": args.sentences, "vong": args.rounds, "gpu": torch.cuda.get_device_name(0)}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
