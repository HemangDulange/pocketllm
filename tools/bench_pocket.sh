#!/bin/sh
# PocketLLM alone: speed, time to first token and peak memory for both 4-bit models.
# Writes benchmarks/final-pocketllm.txt.
set -eu
cd "$(dirname "$0")/.."
out=benchmarks/final-pocketllm.txt
echo "# Machine: $(tools/machine.sh)" > "$out"
for m in 135M-q4 360M-q4; do
  for threads in $(seq 1 "$(nproc)"); do
    for prompt in 32 128 512 1536; do
      echo "$m: $(build-release/pocketllm bench --runs 3 --threads "$threads" --prompt $prompt --generate 48 "models/$m.pllm" 2>/dev/null)" | tee -a "$out"
    done
  done
done
