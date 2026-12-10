#!/usr/bin/env python3
"""PA4 Part C (option 1): post-training quantization of the trained GPT. No retraining.

  python3 partC.py --ckpt gpt1024_ckpt.pt --meta gpt1024_meta.pkl --corpus corpus.txt

Compares three versions of the SAME trained weights:
  fp32          the model as trained
  fp16          weights AND activations (so also the KV cache) in half precision
  int8-weights  every weight matrix rounded to int8 with one scale per row
Writes results_partC.json and samples_partC.txt, prints a markdown table.
"""
import argparse, json, time
import torch
from torch.nn import functional as F
import pa4_gpt_starter as S
from pa4_gpt_starter import cfg, device
from partB import load, gen, table


@torch.no_grad()
def quant_int8(model):
    """Round each weight matrix to int8 (symmetric, one scale per output row). Returns stored bytes.
    shortcut: weights are dequantized back to fp32 for compute, so this measures storage size and
    quality only -- speed and runtime memory equal fp32. Upgrade to int8 kernels to change those."""
    nbytes = 0
    for p in model.parameters():
        if p.dim() < 2: nbytes += p.numel() * 4; continue          # biases / LayerNorm stay fp32
        scale = p.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
        q = (p / scale).round().clamp(-127, 127)
        assert q.abs().max() <= 127
        p.copy_(q * scale); nbytes += p.numel() + scale.numel() * 4
    return nbytes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="gpt1024_ckpt.pt"); ap.add_argument("--meta", default="gpt1024_meta.pkl")
    ap.add_argument("--corpus", default="corpus.txt"); ap.add_argument("--out", default="results_partC.json")
    ap.add_argument("--samples", default="samples_partC.txt")
    args = ap.parse_args()
    model, stoi, itos = load(args.ckpt, args.meta)
    N = cfg.block_size - 1
    _, val, *_ = S.load_data(args.corpus)
    torch.manual_seed(0); cfg.batch_size = 32
    batches = [S.get_batch(val) for _ in range(20)]                  # same held-out text for every variant
    meter = S.EnergyMeter()
    start = lambda B: torch.full((B, 1), stoi["\n"], dtype=torch.long, device=device)

    rows, samples, ref = [], {}, None
    for name in ("fp32", "fp16", "int8-weights"):
        model, _, _ = load(args.ckpt, args.meta)
        nparam = sum(p.numel() for p in model.parameters())
        if name == "fp16": model.half(); wbytes = nparam * 2
        elif name == "int8-weights": wbytes = quant_int8(model)
        else: wbytes = nparam * 4

        # quality: loss on held-out text, and how often the top prediction matches fp32's
        with torch.no_grad():
            losses, preds = [], []
            for x, y in batches:
                lg = model(x)[0].float()
                losses.append(F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1)).item()); preds.append(lg.argmax(-1))
        ref = ref or preds
        agree = sum((p == r).float().mean().item() for p, r in zip(preds, ref)) / len(preds)

        def timed(B):                                                # median of 3 cached generations
            runs = []
            for _ in range(3):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                _, E, dt = S.measure_energy(lambda: gen(model, start(B), N), meter)
                runs.append((dt, E, torch.cuda.max_memory_allocated() - base))
            dt, E, mem = sorted(runs)[1]
            return B * N / dt, (E / (B * N) if E is not None else None), mem / 1e6
        b1, b64 = timed(1), timed(64)

        with torch.no_grad():                                        # compute-bound case: full pass, batch 64
            x = torch.randint(len(stoi), (64, cfg.block_size), device=device)
            for _ in range(5): model(x)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(20): model(x)
            torch.cuda.synchronize(); fwd_ms = 1000 * (time.perf_counter() - t0) / 20

        rows.append({"variant": name, "weight_mb": wbytes / 1e6, "val_loss": sum(losses) / len(losses),
                     "top1_agree_fp32": agree, "b1_tok_s": b1[0], "b1_j_tok": b1[1],
                     "b64_tok_s": b64[0], "b64_j_tok": b64[1], "b64_gen_mem_mb": b64[2], "fwd_b64_ms": fwd_ms})
        torch.manual_seed(0)
        enc = torch.tensor([[stoi.get(c, 0) for c in "In this paper, we"]], device=device)
        samples[name] = "".join(itos[i] for i in gen(model, enc, 300)[0].tolist())

    table(rows, list(rows[0]))
    with open(args.samples, "w") as f:
        for k, v in samples.items(): f.write(f"=== {k} ===\n{v}\n\n")
    json.dump({"ckpt": args.ckpt, "tokens_per_request": N, "rows": rows, "samples": samples}, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} and {args.samples}")
