#!/usr/bin/env python3
"""
quantize_partB.py -- Option 1: quantize the trained GPT and measure memory, speed, quality.

Loads the already-trained checkpoint (no retraining) and compares:
  GPU:  fp32 (baseline)  vs  fp16  vs  bf16          (cast weights with .half() / .to(bfloat16))
  CPU:  fp32 (baseline)  vs  int8 dynamic quantization of all nn.Linear layers
        (PyTorch's int8 dynamic quantization kernels only run on CPU, so int8 is compared
         against an fp32 CPU baseline, not against the GPU numbers.)

For each variant it measures:
  - memory : weight size (serialized state_dict bytes) + peak GPU memory during generation
  - speed  : generation tokens/sec (+ GPU energy per token if NVML is available)
  - quality: val loss / perplexity on the SAME fixed validation batches, plus a sample
             generated with the SAME random seed so you can compare the text side by side.

Usage (run on the GPU machine, in the folder with gpt_ckpt.pt, gpt_meta.pkl, corpus.txt):
  python3 quantize_partB.py --corpus corpus.txt
  python3 quantize_partB.py --corpus corpus.txt --tokens 500 --no-int8
"""
import argparse, io, json, time
import torch, torch.nn as nn
from torch.nn import functional as F
import pa4_gpt_starter as P


def build_model(meta, dev):
    for k, v in meta.get("config", {}).items():
        setattr(P.cfg, k, v)                      # match the trained shape
    m = P.GPT(meta["vocab_size"])
    m.load_state_dict(torch.load(P.cfg.ckpt, map_location="cpu"))
    return m.to(dev).eval()


def weight_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def fixed_val_batches(val_data, n, bs, seed=1234):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ix = torch.randint(len(val_data) - P.cfg.block_size, (bs,), generator=g)
        x = torch.stack([val_data[i:i + P.cfg.block_size] for i in ix])
        y = torch.stack([val_data[i + 1:i + P.cfg.block_size + 1] for i in ix])
        out.append((x, y))
    return out


@torch.no_grad()
def val_loss(model, batches, dev):
    tot = 0.0
    for x, y in batches:
        logits, _ = model(x.to(dev))
        tot += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.to(dev).view(-1)).item()
    return tot / len(batches)


def run_variant(name, model, dev, batches, prompt_ids, itos, tokens, meter):
    print(f"\n---------------- {name} ----------------")
    enc = prompt_ids.to(dev)
    model.generate(enc, 10)                       # warm-up (CUDA kernels, allocator)
    if dev == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(0)                          # same sampling randomness for every variant
    P.device = dev                                # measure_energy syncs only when device=="cuda"
    out, energy, dt = P.measure_energy(lambda: model.generate(enc, tokens), meter if dev == "cuda" else _NoMeter())
    text = "".join(itos[int(i)] for i in out[0].tolist())

    res = {
        "variant": name, "device": dev,
        "weight_mb": weight_mb(model),
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else None,
        "gen_time_s": dt, "tokens": tokens, "tok_per_s": tokens / dt,
        "energy_j": energy, "j_per_token": energy / tokens if energy else None,
        "val_loss": val_loss(model, batches, dev),
        "sample": text[:400],
    }
    import math; res["val_ppl"] = math.exp(res["val_loss"])
    for k in ("weight_mb", "peak_gpu_mem_mb", "tok_per_s", "j_per_token", "val_loss", "val_ppl"):
        v = res[k]
        print(f"{k:16s}: {v:.4f}" if isinstance(v, float) else f"{k:16s}: {v}")
    print("sample:\n" + res["sample"][:300])
    return res


class _NoMeter:
    ok = False
    def power_w(self): return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--ckpt", default="gpt_ckpt.pt")
    ap.add_argument("--meta", default="gpt_meta.pkl")
    ap.add_argument("--prompt", default="Deep learning systems")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--val_batches", type=int, default=50)
    ap.add_argument("--no-int8", action="store_true", help="skip the CPU fp32 vs int8 comparison")
    ap.add_argument("--results", default="results_quant.jsonl")
    args = ap.parse_args()

    import pickle
    P.cfg.ckpt, P.cfg.meta = args.ckpt, args.meta
    with open(args.meta, "rb") as f: meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]
    for k, v in meta.get("config", {}).items(): setattr(P.cfg, k, v)

    _, val_data, _, _, _ = P.load_data(args.corpus)
    batches = fixed_val_batches(val_data, args.val_batches, P.cfg.batch_size)
    prompt_ids = torch.tensor([[stoi.get(c, 0) for c in args.prompt]], dtype=torch.long)
    meter = P.EnergyMeter()
    results = []

    if torch.cuda.is_available():
        results.append(run_variant("fp32-gpu", build_model(meta, "cuda"), "cuda", batches, prompt_ids, itos, args.tokens, meter))
        results.append(run_variant("fp16-gpu", build_model(meta, "cuda").half(), "cuda", batches, prompt_ids, itos, args.tokens, meter))
        if torch.cuda.is_bf16_supported():
            results.append(run_variant("bf16-gpu", build_model(meta, "cuda").to(torch.bfloat16), "cuda", batches, prompt_ids, itos, args.tokens, meter))
    else:
        print("[warn] no CUDA GPU found -- skipping fp16/bf16 GPU variants")

    if not args.no_int8:
        cpu_batches = batches[:max(5, args.val_batches // 5)]   # CPU is slow; use a subset (same for both)
        if torch.backends.quantized.engine == "none":          # e.g. Apple Silicon: pick ARM backend
            torch.backends.quantized.engine = "qnnpack"
        fp32_cpu = build_model(meta, "cpu")
        results.append(run_variant("fp32-cpu", fp32_cpu, "cpu", cpu_batches, prompt_ids, itos, args.tokens, meter))
        int8 = torch.ao.quantization.quantize_dynamic(build_model(meta, "cpu"), {nn.Linear}, dtype=torch.qint8)
        results.append(run_variant("int8-cpu", int8, "cpu", cpu_batches, prompt_ids, itos, args.tokens, meter))

    print("\n================ SUMMARY ================")
    print(f"{'variant':10s} {'weights MB':>10s} {'peak GPU MB':>12s} {'tok/s':>9s} {'J/tok':>8s} {'val loss':>9s} {'ppl':>7s}")
    for r in results:
        pk = f"{r['peak_gpu_mem_mb']:.1f}" if r["peak_gpu_mem_mb"] else "-"
        jt = f"{r['j_per_token']:.4f}" if r["j_per_token"] else "-"
        print(f"{r['variant']:10s} {r['weight_mb']:10.2f} {pk:>12s} {r['tok_per_s']:9.1f} {jt:>8s} {r['val_loss']:9.4f} {r['val_ppl']:7.3f}")
    print("(compare fp16/bf16 against fp32-gpu, and int8 against fp32-cpu)")

    with open(args.results, "a") as f:
        for r in results: f.write(json.dumps(r) + "\n")
    print(f"appended {len(results)} rows to {args.results}")


if __name__ == "__main__":
    main()
