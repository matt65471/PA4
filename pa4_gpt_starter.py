#!/usr/bin/env python3
"""
pa4_gpt_starter.py -- self-contained small-GPT trainer + generator + measurement harness (PA4)

In the style of Karpathy's nanoGPT, but self-contained: model, training loop, generation,
and the SYSTEMS MEASUREMENTS PA4 asks for, all in one file. Runs on the OCI A10 GPU.

PIPELINE (see the PA4 handout):
  1) Build the corpus:   python3 extract_corpus.py --in ./papers --out corpus.txt
  2) Train + measure:    python3 pa4_gpt_starter.py train --corpus corpus.txt
  3) Generate + measure: python3 pa4_gpt_starter.py generate --prompt "Deep learning systems"

WHAT YOU (THE STUDENT) DO: supply the corpus, choose the (small) config, run training,
generate, and READ THE MEASUREMENTS. The GPT, attention, backprop, and training loop are
all here already -- you do not implement them. You study the systems cost.

MEASUREMENTS REPORTED:
  - training: time, GPU memory, throughput (tokens/sec)
  - generation: latency, tokens/sec, KV-cache memory growth vs sequence length
  - ENERGY: GPU energy (via NVML) and JOULES PER TOKEN during generation
Needs: torch, numpy, (pynvml for energy). Install: pip install torch numpy pynvml
"""
import os, sys, time, math, argparse, json, pickle
import numpy as np
import torch, torch.nn as nn
from torch.nn import functional as F

# ----------------------------- config (SMALL by design) -----------------------------
# These are the knobs you choose. Kept small so it trains fast on a tiny corpus.
class Config:
    # model size
    n_layer   = 4        # number of transformer blocks
    n_head    = 4        # attention heads
    n_embd    = 256      # d (model/embedding dimension)  <-- the 'd' from lecture
    block_size= 128      # context length (max tokens attended to)
    dropout   = 0.0
    # training
    batch_size= 32
    max_iters = 2000
    eval_interval = 250
    lr        = 3e-4
    # io
    ckpt      = "gpt_ckpt.pt"
    meta      = "gpt_meta.pkl"

cfg = Config()
device = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------- the GPT model -----------------------------
class Head(nn.Module):
    """one self-attention head (the Q/K/V search-and-retrieve from lecture)."""
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(cfg.n_embd, head_size, bias=False)   # W_K
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False)   # W_Q
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False)   # W_V
        self.register_buffer('tril', torch.tril(torch.ones(cfg.block_size, cfg.block_size)))
        self.dropout = nn.Dropout(cfg.dropout)
    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x); q = self.query(x)
        scores = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5          # QK^T / sqrt(d_k)  -> N x N
        scores = scores.masked_fill(self.tril[:T,:T]==0, float('-inf'))  # causal mask
        A = F.softmax(scores, dim=-1)                                # attention weights
        A = self.dropout(A)
        v = self.value(x)
        return A @ v                                                 # weighted sum of values

class MultiHead(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)         # concat heads -> back to d
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4*cfg.n_embd), nn.ReLU(),         # expand to 4d (the big matmuls)
            nn.Linear(4*cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    """one transformer block: attention -> add&norm -> feed-forward -> add&norm."""
    def __init__(self):
        super().__init__()
        hs = cfg.n_embd // cfg.n_head
        self.sa = MultiHead(cfg.n_head, hs)
        self.ff = FeedForward()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # residual + attention (communicate)
        x = x + self.ff(self.ln2(x))     # residual + feed-forward (compute)
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, cfg.n_embd)        # the embedding table
        self.pos_emb   = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, vocab_size)               # unembedding -> vocab logits
    def forward(self, idx, targets=None):
        B,T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x); x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -cfg.block_size:]
            logits,_ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

# ----------------------------- energy measurement (NVML) -----------------------------
class EnergyMeter:
    """Measures GPU energy via NVML by integrating power over time. CPU RAPL is NOT used
    (not exposed on the cloud VM) -- that's expected; we measure GPU energy."""
    def __init__(self):
        self.ok = False
        try:
            import pynvml; self.nvml = pynvml
            pynvml.nvmlInit()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.ok = True
        except Exception as e:
            print(f"[energy] NVML unavailable ({type(e).__name__}); energy will be skipped.")
    def power_w(self):
        if not self.ok: return None
        try: return self.nvml.nvmlDeviceGetPowerUsage(self.h)/1000.0
        except Exception: return None

def measure_energy(fn, meter, sample_hz=20):
    """Run fn() while sampling GPU power; return (result, energy_joules, elapsed_s).
    Energy = average power x elapsed time (trapezoidal-ish via periodic sampling)."""
    import threading
    samples=[]; stop=threading.Event()
    def sampler():
        while not stop.is_set():
            p=meter.power_w()
            if p is not None: samples.append(p)
            time.sleep(1.0/sample_hz)
    t=threading.Thread(target=sampler); 
    if meter.ok: t.start()
    t0=time.perf_counter(); result=fn()
    if device=="cuda": torch.cuda.synchronize()
    dt=time.perf_counter()-t0
    stop.set()
    if meter.ok: t.join()
    energy = (sum(samples)/len(samples))*dt if samples else None
    return result, energy, dt

# ----------------------------- data -----------------------------
def load_data(corpus_path):
    text = open(corpus_path, encoding="utf-8").read()
    chars = sorted(list(set(text)))                 # char-level vocab (simple; swap for BPE if desired)
    vocab_size = len(chars)
    stoi = {c:i for i,c in enumerate(chars)}; itos = {i:c for c,i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n=int(0.9*len(data)); return data[:n], data[n:], vocab_size, stoi, itos

def get_batch(data):
    ix = torch.randint(len(data)-cfg.block_size, (cfg.batch_size,))
    x = torch.stack([data[i:i+cfg.block_size] for i in ix])
    y = torch.stack([data[i+1:i+cfg.block_size+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters=50):
    """Average loss over several random batches (the per-step loss is noisy)."""
    model.eval(); out = {}
    for name, d in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(d); _, l = model(xb, yb); losses[k] = l.item()
        out[name] = losses.mean().item()
    model.train(); return out

MODEL_KEYS = ("n_layer", "n_head", "n_embd", "block_size", "dropout")

# ----------------------------- train -----------------------------
def train(args):
    train_data, val_data, vocab_size, stoi, itos = load_data(args.corpus)
    print(f"[data] corpus chars={len(train_data)+len(val_data):,}  vocab_size={vocab_size}")
    torch.manual_seed(1337)
    model = GPT(vocab_size).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"[model] n_layer={cfg.n_layer} n_head={cfg.n_head} n_embd={cfg.n_embd} "
          f"block_size={cfg.block_size} batch_size={cfg.batch_size}  params={nparams:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    if device=="cuda": torch.cuda.reset_peak_memory_stats()

    # Timing excludes evaluation (estimate_loss) so throughput reflects training steps only.
    # The first `warmup` iters (CUDA init, allocator growth, kernel selection) are timed separately
    # so we can report a steady-state tokens/sec as well as the end-to-end number.
    warmup = min(args.warmup, cfg.max_iters - 1)
    train_time = 0.0; steady_time = 0.0; steady_tokens = 0; tokens_seen = 0; history = []
    wall0 = time.perf_counter()
    for it in range(cfg.max_iters):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters-1:
            losses = estimate_loss(model, train_data, val_data)
            history.append({"iter": it, **losses})
            print(f"  iter {it:4d}  train {losses['train']:.3f}  val {losses['val']:.3f}")
        if device=="cuda": torch.cuda.synchronize()
        t_step = time.perf_counter()
        xb,yb = get_batch(train_data)
        _,loss = model(xb,yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if device=="cuda": torch.cuda.synchronize()
        step_dt = time.perf_counter() - t_step
        train_time += step_dt; tokens_seen += xb.numel()
        if it >= warmup: steady_time += step_dt; steady_tokens += xb.numel()
    wall = time.perf_counter() - wall0
    final = estimate_loss(model, train_data, val_data)
    history.append({"iter": cfg.max_iters, **final})

    # --- training systems measurements ---
    peak_alloc = torch.cuda.max_memory_allocated()/1e9 if device=="cuda" else None
    peak_resv  = torch.cuda.max_memory_reserved()/1e9 if device=="cuda" else None
    # static memory: fp32 weights + grads + AdamW (2 moments) = 16 bytes/param
    static_gb = nparams*16/1e9
    res = {
        "tag": args.tag, "device": torch.cuda.get_device_name(0) if device=="cuda" else "cpu",
        **{k: getattr(cfg, k) for k in MODEL_KEYS}, "batch_size": cfg.batch_size,
        "max_iters": cfg.max_iters, "params": nparams, "vocab_size": vocab_size,
        "tokens_per_iter": cfg.batch_size*cfg.block_size, "tokens_seen": tokens_seen,
        "wall_time_s": wall, "train_time_s": train_time,
        "throughput_tok_s": tokens_seen/train_time,
        "steady_throughput_tok_s": steady_tokens/steady_time if steady_time else None,
        "ms_per_iter_steady": 1000*steady_time/max(1, cfg.max_iters-warmup),
        "peak_mem_alloc_gb": peak_alloc, "peak_mem_reserved_gb": peak_resv,
        "static_mem_est_gb": static_gb,
        "activation_mem_est_gb": (peak_alloc - static_gb) if peak_alloc else None,
        "final_train_loss": final["train"], "final_val_loss": final["val"], "loss_history": history,
    }
    print("\n=== TRAINING MEASUREMENTS ===")
    print(f"wall time (incl. eval): {wall:.1f} s")
    print(f"training-step time    : {train_time:.1f} s")
    print(f"throughput (all iters): {res['throughput_tok_s']:,.0f} tokens/sec")
    print(f"throughput (steady)   : {res['steady_throughput_tok_s']:,.0f} tokens/sec  "
          f"({res['ms_per_iter_steady']:.1f} ms/iter, first {warmup} iters excluded)")
    if device=="cuda":
        print(f"peak GPU mem allocated: {peak_alloc:.3f} GB  (reserved {peak_resv:.3f} GB)")
        print(f"  ~weights+grads+Adam : {static_gb:.3f} GB   ~activations etc: {peak_alloc-static_gb:.3f} GB")
    print(f"final loss            : train {final['train']:.3f}  val {final['val']:.3f}")

    # save checkpoint + meta (meta stores the model config so generate rebuilds the same shape)
    torch.save(model.state_dict(), cfg.ckpt)
    with open(cfg.meta,"wb") as f:
        pickle.dump({"vocab_size":vocab_size,"stoi":stoi,"itos":itos,
                     "config":{k: getattr(cfg, k) for k in MODEL_KEYS}}, f)
    print(f"saved {cfg.ckpt} and {cfg.meta}")
    if args.results:
        with open(args.results, "a") as f: f.write(json.dumps(res) + "\n")
        print(f"appended results to {args.results}")

# ----------------------------- generate + measure -----------------------------
def generate(args):
    with open(cfg.meta,"rb") as f: meta=pickle.load(f)
    vocab_size, stoi, itos = meta["vocab_size"], meta["stoi"], meta["itos"]
    for k, v in meta.get("config", {}).items(): setattr(cfg, k, v)   # match the trained shape
    model = GPT(vocab_size).to(device)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=device)); model.eval()

    enc = torch.tensor([[stoi.get(c,0) for c in args.prompt]], dtype=torch.long, device=device)
    meter = EnergyMeter()

    # generate while measuring time + energy
    def do_gen(): return model.generate(enc, args.tokens)
    out, energy, dt = measure_energy(do_gen, meter)
    text = "".join(itos[int(i)] for i in out[0].tolist())

    print("\n=== GENERATED TEXT (expect plausible-but-not-knowledgeable; see PA4) ===")
    print(text[:600])
    print("\n=== GENERATION MEASUREMENTS ===")
    print(f"tokens generated      : {args.tokens}")
    print(f"generation time       : {dt:.2f} s")
    print(f"throughput            : {args.tokens/dt:,.1f} tokens/sec")
    if energy is not None:
        print(f"GPU energy (generation): {energy:.1f} J")
        print(f"ENERGY PER TOKEN       : {energy/args.tokens:.4f} J/token")
    else:
        print("GPU energy             : NVML unavailable (CPU RAPL not exposed on cloud VM is normal)")
    # KV-cache growth note: memory grows with sequence length -- students can sweep args.tokens
    if device=="cuda":
        print(f"peak GPU memory        : {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("\n[tip] Re-run with different --tokens to see energy/token and memory vs sequence length.")

# ----------------------------- main -----------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train");    pt.add_argument("--corpus", required=True)
    pg = sub.add_parser("generate"); pg.add_argument("--prompt", default="The system"); pg.add_argument("--tokens", type=int, default=200)
    # optional overrides (defaults = Config above) so sweeps don't need code edits
    for p in (pt, pg):
        p.add_argument("--ckpt", default=None, help="checkpoint path (default gpt_ckpt.pt)")
        p.add_argument("--meta", default=None, help="meta path (default gpt_meta.pkl)")
    for k in ("n_layer", "n_head", "n_embd", "block_size", "batch_size", "max_iters", "eval_interval"):
        pt.add_argument(f"--{k}", type=int, default=None)
    pt.add_argument("--lr", type=float, default=None)
    pt.add_argument("--warmup", type=int, default=20, help="iters excluded from steady-state throughput")
    pt.add_argument("--tag", default="run", help="label stored in the results file")
    pt.add_argument("--results", default=None, help="append a JSON line of measurements to this file")
    args = ap.parse_args()
    for k, v in vars(args).items():
        if v is not None and hasattr(cfg, k): setattr(cfg, k, v)
    if args.cmd=="train": train(args)
    else: generate(args)
