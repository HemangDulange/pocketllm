#!/bin/sh
# Size, peak memory and perplexity of every format. Usage: tools/bench_quality.sh TOKENS [model...]
# Appends to benchmarks/quality.txt.
set -eu
cd "$(dirname "$0")/.."
tokens="$1"; shift
out=benchmarks/quality.txt
[ -f "$out" ] || { echo "# wikitext-2 test split, windows of 1024 tokens. Machine: $(tools/machine.sh)"; } > "$out"
for m in ${*:-135M-float 135M-q8 135M-q4 360M-float 360M-q8 360M-q4}; do
  size=$(stat -c %s "models/$m.pllm" | awk '{printf "%.1f MB", $1/1e6}')
  echo "$m: file $size, $(build-release/pocketllm bench --perplexity tests/data/wikitext2-test.txt --tokens "$tokens" "models/$m.pllm")" | tee -a "$out"
done
