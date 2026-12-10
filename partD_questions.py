#!/usr/bin/env python3
"""
partD_questions.py -- Part D: prompt the trained GPT with the received research questions,
record the outputs, and measure generation systems costs on these real prompts.

For each question it records:
  - the generated text (several samples, different seeds)
  - generation latency, tokens/sec, GPU energy + J/token (NVML)
  - PER-STEP latency and GPU memory vs. sequence length
  - KV-cache size vs. sequence length (analytic: 2 * n_layer * T * n_embd * bytes/elem)
  - corpus grounding: how often each question's key terms appear in the corpus and in the output

NOTE on the "KV cache": the starter model does NOT keep a KV cache -- every step it re-runs
attention over the whole window (last block_size tokens), recomputing K and V. So we report
(a) the KV-cache size a cached implementation WOULD hold at each length, and (b) the measured
per-step latency / memory, which grows with T and then plateaus once T hits block_size
(the context is cropped to block_size, so older tokens fall out of the window).

Usage (on the GPU machine, next to gpt_ckpt.pt / gpt_meta.pkl / corpus.txt):
  python3 partD_questions.py --corpus corpus.txt
Outputs: partD_outputs.md (texts + tables to paste into the report), partD_results.jsonl,
         partD_steps.csv (per-step latency/memory -- plot latency & memory vs seq length)
"""
import argparse, json, pickle, re, time
import torch
import pa4_gpt_starter as P

QUESTIONS = [
    ("Q1", "How does FlashAttention reduce memory accesses during attention computation?",
     ["FlashAttention", "tiling", "SRAM", "HBM", "softmax", "IO-aware", "memory access"]),
    ("Q2", "How does PagedAttention improve memory management during LLM inference?",
     ["PagedAttention", "vLLM", "KV cache", "block", "page", "fragmentation", "virtual memory"]),
    ("Q3", "How does the ZeRO optimizer reduce memory consumption during distributed training?",
     ["ZeRO", "partition", "optimizer state", "gradient", "data parallel", "redundan", "DeepSpeed"]),
]


def sync():
    if P.device == "cuda": torch.cuda.synchronize()


@torch.no_grad()
def generate_measured(model, idx, n_new):
    """Same sampling loop as GPT.generate, but times every step and records memory."""
    steps = []
    for _ in range(n_new):
        T = min(idx.shape[1], P.cfg.block_size)
        if P.device == "cuda": torch.cuda.reset_peak_memory_stats()
        sync(); t0 = time.perf_counter()
        logits, _ = model(idx[:, -P.cfg.block_size:])
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
        sync(); dt = time.perf_counter() - t0
        steps.append({
            "seq_len": idx.shape[1] - 1, "ctx_len": T, "step_ms": dt * 1000,
            "peak_mem_mb": torch.cuda.max_memory_allocated() / 1e6 if P.device == "cuda" else None,
        })
    return idx, steps


def kv_cache_bytes(T, bytes_per=4):
    return 2 * P.cfg.n_layer * T * P.cfg.n_embd * bytes_per   # K and V, every layer, batch 1


def term_counts(text, terms):
    return {t: len(re.findall(re.escape(t), text, flags=re.IGNORECASE)) for t in terms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--ckpt", default="gpt_ckpt.pt")
    ap.add_argument("--meta", default="gpt_meta.pkl")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--samples", type=int, default=3, help="samples (seeds) per question")
    args = ap.parse_args()

    P.cfg.ckpt, P.cfg.meta = args.ckpt, args.meta
    with open(args.meta, "rb") as f: meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]
    for k, v in meta["config"].items(): setattr(P.cfg, k, v)
    model = P.GPT(meta["vocab_size"]).to(P.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=P.device)); model.eval()
    corpus = open(args.corpus, encoding="utf-8").read()
    meter = P.EnergyMeter()
    dev_name = torch.cuda.get_device_name(0) if P.device == "cuda" else "cpu"
    print(f"[model] {dict(meta['config'])}  device={dev_name}")

    # warm-up so the first question doesn't pay CUDA init costs
    model.generate(torch.zeros((1, 1), dtype=torch.long, device=P.device), 20); sync()

    md = [f"# Part D -- received questions\n",
          f"Model: {dict(meta['config'])}, vocab={meta['vocab_size']}, device={dev_name}, "
          f"{args.tokens} new tokens/sample, {args.samples} samples/question\n"]
    rows, step_rows = [], []

    for qid, q, terms in QUESTIONS:
        unk = sorted({c for c in q if c not in stoi})
        enc = torch.tensor([[stoi.get(c, 0) for c in q]], dtype=torch.long, device=P.device)
        md.append(f"\n## {qid}: {q}\n")
        if unk: md.append(f"_Characters not in vocab (mapped to id 0): {unk}_\n")
        corpus_terms = term_counts(corpus, terms)

        for s in range(args.samples):
            torch.manual_seed(s)
            (out, steps), energy, dt = P.measure_energy(lambda: generate_measured(model, enc, args.tokens), meter)
            text = "".join(itos[int(i)] for i in out[0].tolist())
            gen = text[len(q):]
            lat = [st["step_ms"] for st in steps]
            row = {
                "qid": qid, "sample": s, "prompt_len": len(q), "new_tokens": args.tokens,
                "gen_time_s": dt, "tok_per_s": args.tokens / dt,
                "first_token_ms": lat[0], "mean_step_ms": sum(lat) / len(lat),
                "p95_step_ms": sorted(lat)[int(0.95 * len(lat)) - 1],
                "energy_j": energy, "j_per_token": energy / args.tokens if energy else None,
                "peak_mem_mb": max((st["peak_mem_mb"] or 0) for st in steps) or None,
                "kv_cache_kb_at_end": kv_cache_bytes(min(out.shape[1], P.cfg.block_size)) / 1e3,
                "output_terms": term_counts(gen, terms), "corpus_terms": corpus_terms,
                "output": gen,
            }
            rows.append(row)
            for st in steps: step_rows.append({"qid": qid, "sample": s, **st,
                                               "kv_cache_kb": kv_cache_bytes(st["ctx_len"]) / 1e3})
            print(f"{qid} s{s}: {row['tok_per_s']:.1f} tok/s, mean step {row['mean_step_ms']:.2f} ms, "
                  f"peak mem {row['peak_mem_mb']} MB, J/tok {row['j_per_token']}")
            md.append(f"\n**Sample {s}** (seed {s}):\n\n```\n{q}{gen}\n```\n")

        md.append(f"\nKey-term counts in corpus: {corpus_terms}\n")
        md.append(f"\nKey-term counts in outputs (per sample): "
                  f"{[r['output_terms'] for r in rows if r['qid'] == qid]}\n")

    # systems table
    md.append("\n## Systems measurements\n")
    md.append("| Q | sample | prompt chars | tok/s | first-token ms | mean step ms | p95 step ms | peak GPU MB | J/token | KV cache @end (KB, fp32) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    f = lambda v, p=2: "-" if v is None else f"{v:.{p}f}"
    for r in rows:
        md.append(f"| {r['qid']} | {r['sample']} | {r['prompt_len']} | {f(r['tok_per_s'],1)} | {f(r['first_token_ms'])} | "
                  f"{f(r['mean_step_ms'])} | {f(r['p95_step_ms'])} | {f(r['peak_mem_mb'],1)} | {f(r['j_per_token'],4)} | "
                  f"{f(r['kv_cache_kb_at_end'],0)} |")
    md.append(f"\nKV-cache formula: 2 x n_layer({P.cfg.n_layer}) x T x n_embd({P.cfg.n_embd}) x 4 B "
              f"= {kv_cache_bytes(1)/1e3:.1f} KB/token; capped at block_size={P.cfg.block_size} "
              f"-> max {kv_cache_bytes(P.cfg.block_size)/1e6:.2f} MB. The starter model recomputes K/V "
              f"each step (no cache), so per-step cost grows with T until T = block_size, then plateaus.\n")

    open("partD_outputs.md", "w").write("\n".join(md))
    with open("partD_results.jsonl", "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    with open("partD_steps.csv", "w") as fh:
        keys = list(step_rows[0].keys()); fh.write(",".join(keys) + "\n")
        for st in step_rows: fh.write(",".join("" if st[k] is None else str(st[k]) for k in keys) + "\n")
    print("\nwrote partD_outputs.md, partD_results.jsonl, partD_steps.csv")


if __name__ == "__main__":
    main()
