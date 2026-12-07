#!/usr/bin/env bash
# Part A one-axis scaling sweep: vary BLOCK SIZE (context length), hold everything else fixed.
# Each run gets its own checkpoint so nothing overwrites the main model.
# Usage: bash sweep_partA.sh [corpus.txt] [iters]
set -euo pipefail
CORPUS=${1:-corpus.txt}
ITERS=${2:-500}
OUT=results_sweep.jsonl
mkdir -p sweep_ckpts
for BS in 64 128 256 512 1024; do
  echo "================ block_size=$BS ================"
  python3 pa4_gpt_starter.py train --corpus "$CORPUS" \
      --block_size "$BS" --max_iters "$ITERS" --eval_interval "$ITERS" \
      --ckpt "sweep_ckpts/ckpt_bs$BS.pt" --meta "sweep_ckpts/meta_bs$BS.pkl" \
      --tag "block_size=$BS" --results "$OUT" \
    || echo "block_size=$BS FAILED (likely out of memory) -- record that as a result too"
done
python3 summarize_partA.py "$OUT"
