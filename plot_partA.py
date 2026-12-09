#!/usr/bin/env python3
"""
plot_partA.py -- make the Part A report figures from the training results.

Reads:   results_baseline.jsonl  (one long run, has loss_history)
         results_sweep.jsonl     (block-size sweep, one line per run)
Writes:  figures/partA_loss_curve.png
         figures/partA_memory_vs_block.png
         figures/partA_throughput_vs_block.png
         figures/partA_sweep_table.md   (fit coefficients + derived columns)

Usage:   python3 plot_partA.py [--baseline results_baseline.jsonl] [--sweep results_sweep.jsonl] [--out figures]
Needs:   pip install matplotlib numpy
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# palette (validated categorical slots 1-3) + text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7,
})

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def pow2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()

def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)
    ax.plot([x], [y], "o", color=color, ms=5)

# ---------------------------------------------------------------- 1. loss curve
def plot_loss(base, out):
    h = base["loss_history"]
    it = [p["iter"] for p in h]; tr = [p["train"] for p in h]; va = [p["val"] for p in h]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(it, tr, color=BLUE, label="train")
    ax.plot(it, va, color=ORANGE, label="validation")
    ax.axhline(np.log(base["vocab_size"]), color=TEXT2, lw=1, ls=":")
    ax.annotate(f"uniform guess: ln({base['vocab_size']}) = {np.log(base['vocab_size']):.2f}",
                (it[-1], np.log(base["vocab_size"])), xytext=(0, 5), textcoords="offset points",
                ha="right", fontsize=8.5, color=TEXT2)
    end_label(ax, it[-1], tr[-1], f"train {tr[-1]:.3f}", BLUE, dy=-7)
    end_label(ax, it[-1], va[-1], f"val {va[-1]:.3f}", ORANGE, dy=7)
    ax.set_xlim(0, it[-1] * 1.17); ax.set_ylim(0, max(tr[0], va[0]) * 1.08)
    ax.set_xlabel("training iteration"); ax.set_ylabel("cross-entropy loss (nats / char)")
    ax.set_title(f"Baseline training loss\n{base['n_layer']} layers, {base['n_head']} heads, d={base['n_embd']}, "
                 f"block {base['block_size']}, batch {base['batch_size']}, {base['params']/1e6:.2f}M params",
                 fontsize=10)
    ax.legend(loc="upper right", bbox_to_anchor=(0.86, 0.92))
    fig.tight_layout(); fig.savefig(os.path.join(out, "partA_loss_curve.png")); plt.close(fig)

# ---------------------------------------------------------------- 2. memory vs block size
def fit_memory(rows):
    """Least-squares fit  act_GB = a*T + b*T^2  (no intercept: zero context -> zero activations)."""
    T = np.array([r["block_size"] for r in rows], float)
    y = np.array([r["activation_mem_est_gb"] for r in rows], float)
    A = np.stack([T, T**2], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return T, y, a, b

def plot_memory(rows, out):
    T, y, a, b = fit_memory(rows)
    r0 = rows[0]
    analytic_b = r0["batch_size"] * r0["n_head"] * r0["n_layer"] * 4 / 1e9   # one fp32 BxTxT attn matrix per head/layer
    Tf = np.geomspace(T.min(), T.max(), 200)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(Tf, a*Tf + b*Tf**2, color=BLUE, label=f"fit: {a*1e3:.2f}e-3·T + {b*1e6:.2f}e-6·T²")
    ax.plot(Tf, a*Tf, color=ORANGE, lw=1.5, ls="--", label="linear term (per-token activations)")
    ax.plot(Tf, b*Tf**2, color=AQUA, lw=1.5, ls="--", label="quadratic term (T×T attention matrices)")
    ax.plot(T, y, "o", color=BLUE, mec="white", mew=2, ms=9, zorder=5, label="measured activation memory")
    for t, v in zip(T, y):
        ax.annotate(f"{v:.2f} GB", (t, v), xytext=(-8, 8), textcoords="offset points",
                    ha="right", fontsize=8.5, color=TEXT)
    Tx = a / b
    ax.axvline(Tx, color=TEXT2, lw=1, ls=":")
    ax.annotate(f"terms equal at T≈{Tx:.0f}", (Tx, y.max()*0.55), xytext=(-5, 0),
                textcoords="offset points", ha="right", fontsize=8.5, color=TEXT2)
    pow2_axis(ax, [int(t) for t in T])
    ax.set_xlabel("block size T (context length, tokens)"); ax.set_ylabel("activation memory (GB)")
    ax.set_title(f"Training activation memory vs block size\nbatch {r0['batch_size']}; "
                 f"weights+grads+Adam ≈ {r0['static_mem_est_gb']:.3f} GB (constant, not shown)", fontsize=10)
    ax.text(0.01, 0.62, f"fitted T² coeff {b*1e9:,.0f} B/T²  vs  analytic B·H·L·4 = {analytic_b*1e9:,.0f} B/T²",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_ylim(0, y.max()*1.15)
    fig.tight_layout(); fig.savefig(os.path.join(out, "partA_memory_vs_block.png")); plt.close(fig)
    return a, b, analytic_b

# ---------------------------------------------------------------- 3. throughput vs block size
def plot_throughput(rows, out):
    T = np.array([r["block_size"] for r in rows], float)
    tps = np.array([r["steady_throughput_tok_s"] for r in rows]) / 1e3
    ms = np.array([r["ms_per_iter_steady"] for r in rows])
    ticks = [int(t) for t in T]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) throughput
    ax1.plot(T, tps, "-o", color=BLUE, mec="white", mew=2, ms=9)
    for t, v in zip(T, tps):
        ax1.annotate(f"{v:,.0f}k", (t, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    ipk = int(np.argmax(tps))
    ax1.annotate("peak", (T[ipk], tps[ipk]), xytext=(0, 22), textcoords="offset points",
                 ha="center", fontsize=8.5, color=TEXT2)
    pow2_axis(ax1, ticks); ax1.set_ylim(0, tps.max()*1.25)
    ax1.set_xlabel("block size T (tokens)"); ax1.set_ylabel("training throughput (thousand tokens / s)")
    ax1.set_title("(a) Training throughput vs block size")

    # (b) step time with reference scalings from the T=128 point
    i0 = list(T).index(128) if 128 in T else 0
    ax2.plot(T, ms, "-o", color=BLUE, mec="white", mew=2, ms=9, label="measured", zorder=5)
    ax2.plot(T[i0:], ms[i0]*(T[i0:]/T[i0]), color=ORANGE, lw=1.5, ls="--", label="∝ T (linear, from T=128)")
    ax2.plot(T[i0:], ms[i0]*(T[i0:]/T[i0])**2, color=AQUA, lw=1.5, ls="--", label="∝ T² (quadratic, from T=128)")
    for t, v in zip(T, ms):
        ax2.annotate(f"{v:.1f}", (t, v), xytext=(-6, 8), textcoords="offset points", ha="right", fontsize=8.5)
    pow2_axis(ax2, ticks); ax2.set_yscale("log", base=2)
    ax2.set_yticks([16, 32, 64, 128, 256, 512, 1024]); ax2.set_yticklabels(["16","32","64","128","256","512","1024"])
    ax2.set_ylim(12, 1400)
    ax2.set_xlabel("block size T (tokens)"); ax2.set_ylabel("ms per training step (log scale)")
    ax2.set_title("(b) Step time vs block size")
    ax2.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "partA_throughput_vs_block.png")); plt.close(fig)

# ---------------------------------------------------------------- table
def write_table(rows, a, b, analytic_b, out):
    lines = ["| block size | tokens/iter | ms/iter | step-time ratio | tok/s | µs/token | peak GB | activation GB | act ratio | fit GB | val loss (500 it) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    prev = None
    for r in rows:
        T = r["block_size"]; act = r["activation_mem_est_gb"]; ms = r["ms_per_iter_steady"]
        ratio = f"{ms/prev['ms_per_iter_steady']:.2f}×" if prev else "–"
        aratio = f"{act/prev['activation_mem_est_gb']:.2f}×" if prev else "–"
        lines.append(f"| {T} | {r['tokens_per_iter']:,} | {ms:.1f} | {ratio} | {r['steady_throughput_tok_s']:,.0f} | "
                     f"{1000*ms/r['tokens_per_iter']:.2f} | {r['peak_mem_alloc_gb']:.3f} | {act:.3f} | {aratio} | "
                     f"{a*T + b*T*T:.3f} | {r['final_val_loss']:.3f} |")
        prev = r
    lines += ["", f"Memory fit: activation_GB = {a:.4e}·T + {b:.4e}·T²",
              f"Fitted T² coefficient = {b*1e9:,.0f} bytes; analytic (one fp32 B×T×T attention matrix per head per layer) = {analytic_b*1e9:,.0f} bytes",
              f"Linear and quadratic terms are equal at T ≈ {a/b:.0f}"]
    with open(os.path.join(out, "partA_sweep_table.md"), "w") as f: f.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="results_baseline.jsonl")
    ap.add_argument("--sweep", default="results_sweep.jsonl")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base = load(args.baseline)[-1]
    sweep = sorted(load(args.sweep), key=lambda r: r["block_size"])
    plot_loss(base, args.out)
    a, b, ab = plot_memory(sweep, args.out)
    plot_throughput(sweep, args.out)
    write_table(sweep, a, b, ab, args.out)
    print(f"wrote figures to {args.out}/  (fit: a={a:.4e} GB/T, b={b:.4e} GB/T^2, crossover T≈{a/b:.0f})")
