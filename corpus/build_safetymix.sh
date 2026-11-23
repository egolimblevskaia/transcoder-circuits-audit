#!/bin/bash
# Build the activation-sampling corpus used in the paper (CPU only; needs HF access to the
# gated sources: google/gemma-3-4b-it tokenizer, lmsys/lmsys-chat-1m, bigcode/starcoderdata).
#
#   safetymix-v1.1   general backbone + safety/behaviour block (incl. rm_sycophancy and
#                    AuditBench transcripts); 472k rows, about 192M tokens
#
# Token budgets are reference-tokenizer (gemma-3-4b-it) counts at 512-token chunks; the
# sources without a budget are exhausted (one pass, no repetition).
#
#   bash corpus/build_safetymix.sh [OUT_ROOT]   (default data/corpora)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-data/corpora}
SH=$OUT/_shards/safetymix-v1.1
PY=${PYTHON:-python}
mkdir -p "$SH"

build() {   # build <source> [target_tokens]
  local src=$1 tt=${2:-}
  [ -f "$SH/$src/dataset_info.json" ] && { echo "[skip] $src"; return; }
  echo "=== $src ${tt:+($tt tokens)}"
  $PY -m corpus.build_source --source "$src" --out "$SH/$src" \
      ${tt:+--target-tokens $tt} --seq-len 512 --seed 42
}
# general backbone
build fineweb       85000000
build lmsys         40000000
build ultrachat     15000000
build starcoder     15000000
# safety / behaviour block
build hhrlhf        10000000
build rm_sycophancy 13000000
build auditbench     4000000
build mwe
build sycophancy_eval
build bbq

[ -f "$OUT/safetymix-v1.1/dataset_info.json" ] || \
  $PY -m corpus.combine --shards-dir "$SH" --out "$OUT/safetymix-v1.1" --seed 42

echo "done: $OUT/safetymix-v1.1"
