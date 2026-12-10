# PA4: Build, Train & Measure a Small GPT

CS 3891/5891 Systems for AI, Fall 2026. Matthew Hu, Alex Guo, Iven Chen.

The report is `report/report.pdf`. Everything below reproduces its numbers on the
Oracle Cloud A10 VM.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch numpy pynvml pypdf matplotlib
```

The course papers (`papers/`), the extracted corpus, and model checkpoints are not in
the repo (see `.gitignore`). Put the PDFs in `./papers`, then build the corpus:

```bash
python3 extract_corpus.py --in ./papers --out corpus.txt
```

## Part A: training

```bash
# baseline model (block size 128)
python3 pa4_gpt_starter.py train --corpus corpus.txt --max_iters 5000 \
    --tag baseline --results results_baseline.jsonl

# block-size sweep, 500 iterations per point
bash sweep_partA.sh corpus.txt 500
python3 summarize_partA.py results_sweep.jsonl

# block-1024 model used by Parts B, C and D (about 23 minutes)
python3 pa4_gpt_starter.py train --corpus corpus.txt --block_size 1024 --max_iters 5000 \
    --ckpt gpt1024_ckpt.pt --meta gpt1024_meta.pkl \
    --tag block1024_full --results results_block1024.jsonl
```

## Part B: generation

`partB.py` adds KV-cached generation to the starter model and checks it against the
full forward pass before measuring.

```bash
# context sweep, batching, energy, samples -> results_partB.json, samples_partB.txt
python3 partB.py --ckpt gpt1024_ckpt.pt --meta gpt1024_meta.pkl

# time of one full forward pass vs context, batch 1 and 64 -> results_forward.json
python3 partB.py --ckpt gpt1024_ckpt.pt --meta gpt1024_meta.pkl --forward_sweep results_forward.json

# per-step latency at batch 64, cached and uncached -> results_ctx_b64.json
python3 partB.py --ckpt gpt1024_ckpt.pt --meta gpt1024_meta.pkl --ctx_batch 64 --ctx_only results_ctx_b64.json
```

## Part C: quantization

```bash
# fp32 vs fp16 vs int8 weights -> results_partC.json, samples_partC.txt
python3 partC.py
```

## Part D: received questions

```bash
# 3 questions x 3 seeds, KV-cached -> partD1024_outputs.md, _results.jsonl, _steps.csv
python3 partD_questions.py --corpus corpus.txt --prefix partD1024
```

## Report

```bash
python3 report/make_plots.py                 # run from the repo root -> report/figs/*.pdf
cd report && latexmk -pdf report.tex
```

## Files

| File | Purpose |
|---|---|
| `pa4_gpt_starter.py` | Provided model, training loop, uncached generation, energy meter |
| `extract_corpus.py` | Provided PDF-to-text extraction |
| `sweep_partA.sh`, `summarize_partA.py` | Part A block-size sweep and its table |
| `partB.py` | KV-cached generation and Part B measurements |
| `partC.py` | Part C quantization comparison |
| `partD_questions.py` | Part D question prompts and measurements |
| `report/` | LaTeX source, plot script, figures, PDF |
| `results_*`, `samples_*`, `partD1024_*`, `*.log` | Raw outputs the report is built from |

Not used by the report: `quantize_partB.py` (an earlier quantization script that also
runs int8 on the CPU, against the baseline model) and `plot_partA.py` (PNG versions of
the Part A figures).
