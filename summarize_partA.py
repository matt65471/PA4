#!/usr/bin/env python3
"""Print a markdown table from the JSONL written by pa4_gpt_starter.py train --results."""
import json, sys
path = sys.argv[1] if len(sys.argv) > 1 else "results_sweep.jsonl"
rows = [json.loads(l) for l in open(path) if l.strip()]
cols = [("tag","tag","{}"), ("params","params","{:,}"), ("tokens_per_iter","tok/iter","{:,}"),
        ("ms_per_iter_steady","ms/iter","{:.1f}"), ("steady_throughput_tok_s","tok/s","{:,.0f}"),
        ("train_time_s","train s","{:.1f}"), ("peak_mem_alloc_gb","peak GB","{:.3f}"),
        ("activation_mem_est_gb","act GB","{:.3f}"), ("final_val_loss","val loss","{:.3f}")]
print("| " + " | ".join(c[1] for c in cols) + " |")
print("|" + "---|"*len(cols))
for r in rows:
    print("| " + " | ".join((f.format(r[k]) if r.get(k) is not None else "-") for k,_,f in cols) + " |")
