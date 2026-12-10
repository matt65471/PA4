#!/usr/bin/env python3
"""Draw the Part A / Part B figures from the results files. Needs matplotlib.
   Run from the repo root:  python3 report/make_plots.py   -> report/figs/*.pdf"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("report/figs", exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
base, sweep, long_ = jl("results_baseline.jsonl")[0], jl("results_sweep.jsonl"), jl("results_block1024.jsonl")[0]
B = json.load(open("results_partB.json"))
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})

def save(fig, name): fig.tight_layout(); fig.savefig(f"report/figs/{name}.pdf"); plt.close(fig)
def log2x(ax, xs): ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels(xs)

# A1: loss curves
fig, ax = plt.subplots(figsize=(5, 3))
for r, name in ((base, "block 128"), (long_, "block 1024")):
    h = r["loss_history"][:-1]
    ax.plot([x["iter"] for x in h], [x["train"] for x in h], "--", label=f"{name} train")
    ax.plot([x["iter"] for x in h], [x["val"] for x in h], label=f"{name} val")
ax.set(xlabel="iteration", ylabel="cross-entropy loss", ylim=(1.2, 3.2)); ax.legend()
save(fig, "a_loss")

# A2: block-size sweep
bs = [r["block_size"] for r in sweep]
fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
for ax, key, lab, scale in ((axs[0], "ms_per_iter_steady", "ms per iteration", 1),
                            (axs[1], "steady_throughput_tok_s", "training throughput (k tokens/s)", 1e-3),
                            (axs[2], "peak_mem_alloc_gb", "peak GPU memory (GB)", 1)):
    ax.plot(bs, [r[key] * scale for r in sweep], "o-"); log2x(ax, bs); ax.set(xlabel="block size", ylabel=lab)
axs[0].set_yscale("log"); axs[2].set_yscale("log")
axs[2].plot(bs, [sweep[0]["peak_mem_alloc_gb"] * b / bs[0] for b in bs], ":", color="gray", label="linear in block size")
axs[2].legend()
save(fig, "a_sweep")

# B1: KV memory + per-token latency vs context
ctx = B["context_sweep"]; xs = [r["context"] for r in ctx]
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
axs[0].plot(xs, [r["kv_mem_measured_mb"] for r in ctx], "o", label="measured")
axs[0].plot(xs, [r["kv_mem_formula_mb"] for r in ctx], "-", label=r"$2 \cdot L \cdot T \cdot d \cdot 4$ bytes")
axs[0].set(xlabel="context length (tokens)", ylabel="KV cache memory (MB)"); axs[0].legend()
B64 = json.load(open("results_ctx_b64.json"))["per_token_log"]
for src, bl, ls in ((B["per_token_log"], "batch 1", "-"), (B64, "batch 64", "--")):
    for name, col in (("uncached", "C0"), ("cached", "C1")):
        log = src[name]; w = 16      # rolling mean over 16 tokens
        T = [log[i][0] for i in range(w, len(log))]
        ms = [1000 * sum(x[1] for x in log[i - w:i]) / w for i in range(w, len(log))]
        axs[1].plot(T, ms, ls, color=col, label=f"{name}, {bl}")
axs[1].set(xlabel="context length (tokens)", ylabel="ms per generation step", yscale="log"); axs[1].legend(fontsize=7)
save(fig, "b_context")

# B2: batching and energy (cached rows only)
rows = [r for r in B["batch_sweep"] if r["mode"] == "cached"]; bx = [r["batch"] for r in rows]
fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
axs[0].plot(bx, [r["tok_s"] / 1e3 for r in rows], "o-"); axs[0].set(ylabel="throughput (k tokens/s)")
axs[1].plot(bx, [r["total_s"] for r in rows], "o-"); axs[1].set(ylabel=f"latency per request (s, {B['tokens_per_request']} tokens)")
axs[2].plot(bx, [r["j_per_tok"] for r in rows], "o-", label="total")
axs[2].plot(bx, [r["j_per_tok_above_idle"] for r in rows], "s--", label="above idle")
axs[2].set(ylabel="GPU energy (J/token)", yscale="log"); axs[2].legend()
for ax in axs: log2x(ax, bx); ax.set_xlabel("batch size (concurrent requests)"); ax.tick_params(axis="x", labelsize=7)
save(fig, "b_batch")
# C: quantization, each metric relative to fp32
C = json.load(open("results_partC.json"))["rows"]
mets = [("weight_mb", "weight\nstorage"), ("b64_gen_mem_mb", "generation\nmemory (b64)"), ("fwd_b64_ms", "full forward\ntime (b64)"),
        ("b64_tok_s", "cached gen\ntokens/s (b64)"), ("b64_j_tok", "J/token\n(b64)"), ("val_loss", "validation\nloss")]
fig, ax = plt.subplots(figsize=(7.5, 3))
for i, r in enumerate(C):
    ax.bar([j + (i - 1) * 0.27 for j in range(len(mets))], [r[k] / C[0][k] for k, _ in mets], 0.27, label=r["variant"])
ax.set_xticks(range(len(mets))); ax.set_xticklabels([m[1] for m in mets], fontsize=7)
ax.set(ylabel="relative to fp32"); ax.axhline(1, color="gray", lw=0.5); ax.grid(axis="x", visible=False); ax.legend(fontsize=7)
save(fig, "c_quant")
# D: per-step latency and measured KV-cache memory on the question prompts (seed 0)
import csv
D = [r for r in csv.DictReader(open("partD1024_steps.csv")) if r["sample"] == "0"]
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
for q in ("Q1", "Q2", "Q3"):
    r = [x for x in D if x["qid"] == q]; x = [int(v["seq_len"]) for v in r]
    axs[0].plot(x, [float(v["step_ms"]) for v in r], lw=0.8, label=q)
    axs[1].plot(x, [float(v["kv_mem_mb"]) for v in r], lw=1.2, label=f"{q} measured")
xs = [0, 400]; axs[1].plot(xs, [2 * 4 * t * 256 * 4 / 1e6 for t in xs], ":", color="gray", label="formula")
axs[0].set(ylabel="ms per generation step", ylim=(0, 7)); axs[1].set(ylabel="KV-cache memory (MB)")
for ax in axs: ax.set_xlabel("sequence length (prompt + generated)"); ax.legend(fontsize=7)
save(fig, "d_steps")
print("wrote report/figs/")
