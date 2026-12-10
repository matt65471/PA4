#!/usr/bin/env python3
"""PA4 Part B: KV-cached generation + generation-systems measurements.

  python3 partB.py --ckpt gpt1024_ckpt.pt --meta gpt1024_meta.pkl

Writes results_partB.json and samples_partB.txt, prints markdown tables:
  1) per-token latency, tokens/sec and KV-cache memory vs context length (cached vs uncached)
  2) batching: throughput vs latency, peak memory, GPU energy and joules/token
  3) text samples
"""
import argparse, json, pickle, time
import torch
from torch.nn import functional as F
import pa4_gpt_starter as S
from pa4_gpt_starter import cfg, device

assert device == "cuda", "Part B measurements need the GPU"


def load(ckpt, meta_path):
    meta = pickle.load(open(meta_path, "rb"))
    for k, v in meta["config"].items(): setattr(cfg, k, v)
    model = S.GPT(meta["vocab_size"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)); model.eval()
    return model, meta["stoi"], meta["itos"]


def step(model, tok, t, cache):
    """Run ONE token (B,1) at position t, attending to cached keys/values.
    cache[layer] = [K, V], each (B, n_head, T, head_size), grown by one row per call."""
    x = model.token_emb(tok) + model.pos_emb.weight[t]
    for blk, c in zip(model.blocks, cache):
        h = blk.ln1(x)
        q, k, v = (torch.stack([getattr(hd, n)(h) for hd in blk.sa.heads], 1) for n in ("query", "key", "value"))
        c[0] = k if c[0] is None else torch.cat([c[0], k], 2)
        c[1] = v if c[1] is None else torch.cat([c[1], v], 2)
        att = F.softmax(q @ c[0].transpose(-2, -1) * q.shape[-1] ** -0.5, dim=-1)   # (B,H,1,T), no mask needed
        out = (att @ c[1]).transpose(1, 2).reshape(x.shape[0], 1, -1)               # concat heads -> (B,1,d)
        x = x + blk.sa.proj(out)
        x = x + blk.ff(blk.ln2(x))
    return model.head(model.ln_f(x))[:, -1]


@torch.no_grad()
def gen(model, idx, n, cached=True, log=None):
    """Sample n tokens. log (optional) collects (context_len, seconds, bytes_allocated) per token."""
    # shortcut: stops at block_size (learned absolute positions invalidate cached K/V if the
    # window slides); upgrade to relative/rotary positions to generate past the context.
    assert idx.shape[1] + n <= cfg.block_size, "prompt + new tokens must fit in block_size"
    cache = [[None, None] for _ in model.blocks]
    if cached:
        for t in range(idx.shape[1] - 1): step(model, idx[:, t:t + 1], t, cache)     # prefill from prompt
    for _ in range(n):
        t0 = time.perf_counter(); T = idx.shape[1]
        logits = step(model, idx[:, -1:], T - 1, cache) if cached else model(idx)[0][:, -1]
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits.float(), dim=-1), 1)], 1)
        if log is not None:
            torch.cuda.synchronize()
            log.append((T, time.perf_counter() - t0, torch.cuda.memory_allocated()))
    return idx


def table(rows, cols):
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows: print("| " + " | ".join(f"{r[c]:,.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="gpt_ckpt.pt"); ap.add_argument("--meta", default="gpt_meta.pkl")
    ap.add_argument("--out", default="results_partB.json"); ap.add_argument("--samples", default="samples_partB.txt")
    ap.add_argument("--max_batch", type=int, default=512)
    ap.add_argument("--ctx_batch", type=int, default=1, help="batch size for the context-length sweep")
    ap.add_argument("--ctx_only", metavar="OUT.json", help="only run the context sweep, save its per-token log, exit")
    ap.add_argument("--forward_sweep", metavar="OUT.json", help="only time full forward passes vs context, then exit")
    args = ap.parse_args()
    model, stoi, itos = load(args.ckpt, args.meta)
    L, d, N = cfg.n_layer, cfg.n_embd, cfg.block_size - 1
    torch.manual_seed(0)
    start = lambda B: torch.full((B, 1), stoi["\n"], dtype=torch.long, device=device)

    # self-check (also warms up CUDA): cached logits must match the plain full forward
    with torch.no_grad():
        x = torch.randint(len(stoi), (2, 48), device=device); cache = [[None, None] for _ in model.blocks]
        for t in range(48): lg = step(model, x[:, t:t + 1], t, cache)
        assert torch.allclose(lg, model(x)[0][:, -1], atol=1e-3), "KV-cached logits differ from full forward"
    gen(model, start(1), 32, cached=False)
    print(f"[ok] KV cache matches full forward. model: L={L} H={cfg.n_head} d={d} block={cfg.block_size}")

    if args.forward_sweep:   # cost of ONE uncached step (full forward pass) vs context, idle vs loaded GPU
        rows = []
        with torch.no_grad():
            for T in (16, 32, 64, 128, 256, 512, 1024):
                if T > cfg.block_size: break
                r = {"context": T}
                for Bsz in (1, 64):
                    x = torch.randint(len(stoi), (Bsz, T), device=device)
                    for _ in range(5): model(x)                      # warm-up
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    for _ in range(30): model(x)
                    torch.cuda.synchronize(); r[f"batch{Bsz}_ms"] = 1000 * (time.perf_counter() - t0) / 30
                rows.append(r)
        table(rows, list(rows[0])); json.dump(rows, open(args.forward_sweep, "w"), indent=1); raise SystemExit

    # ---- 1) latency / throughput / KV memory vs context length (batch 1) ----
    logs = {}
    for name, cached in (("cached", True), ("uncached", False)):
        torch.cuda.empty_cache(); base = torch.cuda.memory_allocated(); logs[name] = []
        gen(model, start(args.ctx_batch), N, cached, logs[name])
        logs[name] = [(T, dt, m - base) for T, dt, m in logs[name]]
    if args.ctx_only:
        json.dump({"batch": args.ctx_batch, "per_token_log": logs}, open(args.ctx_only, "w")); raise SystemExit
    ctx_rows = []; T = 16
    while T <= N + 1:
        win = lambda name: [r for r in logs[name] if T - 16 < r[0] <= T]     # mean over the last 16 tokens
        c_ms = 1000 * sum(r[1] for r in win("cached")) / len(win("cached"))
        u_ms = 1000 * sum(r[1] for r in win("uncached")) / len(win("uncached"))
        Tm = win("cached")[-1][0]
        ctx_rows.append({"context": Tm, "cached_ms_tok": c_ms, "cached_tok_s": 1000 / c_ms,
                         "uncached_ms_tok": u_ms, "uncached_tok_s": 1000 / u_ms,
                         "kv_mem_measured_mb": win("cached")[-1][2] / 1e6,
                         "kv_mem_formula_mb": 2 * L * Tm * d * 4 / 1e6})     # K and V, fp32, per layer
        T *= 2
    print("\n## Context length sweep (batch 1)"); table(ctx_rows, list(ctx_rows[0]))

    # ---- 2) batching + energy (each request generates N tokens with the KV cache) ----
    meter = S.EnergyMeter(); time.sleep(2)
    idle_w = sum(meter.power_w() for _ in range(20)) / 20 if meter.ok else None
    def run(B, cached):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        _, E, dt = S.measure_energy(lambda: gen(model, start(B), N, cached), meter)
        r = {"mode": "cached" if cached else "uncached", "batch": B, "total_s": dt, "ms_per_step": 1000 * dt / N,
             "tok_s": B * N / dt, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        if E is not None:
            r.update(avg_power_w=E / dt, j_per_tok=E / (B * N), j_per_tok_above_idle=(E - idle_w * dt) / (B * N))
        return r
    batch_rows = [run(1, False)]; B = 1
    while B <= args.max_batch: batch_rows.append(run(B, True)); B *= 2
    print(f"\n## Batching + energy ({N} tokens per request; idle GPU power {idle_w and round(idle_w, 1)} W)")
    table(batch_rows, list(batch_rows[0]))

    # ---- 3) samples ----
    prompts = ["In this paper, we", "The key idea of the transformer is", "Our experiments show that",
               "Abstract\n", "What is the KV cache?"]
    samples = []
    for p in prompts:
        enc = torch.tensor([[stoi.get(c, 0) for c in p]], device=device)
        samples.append({"prompt": p, "text": "".join(itos[i] for i in gen(model, enc, 500)[0].tolist())})
    with open(args.samples, "w") as f:
        for s in samples: f.write(f"=== PROMPT: {s['prompt']!r} ===\n{s['text']}\n\n")
    print(f"\n## Sample\n{samples[0]['text'][:400]}")

    json.dump({"ckpt": args.ckpt, "config": {k: getattr(cfg, k) for k in S.MODEL_KEYS}, "tokens_per_request": N,
               "idle_power_w": idle_w, "context_sweep": ctx_rows, "batch_sweep": batch_rows, "samples": samples,
               "per_token_log": {k: [(T, dt) for T, dt, _ in v] for k, v in logs.items()}}, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} and {args.samples}")
