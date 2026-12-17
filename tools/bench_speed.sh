#!/bin/sh
# Measures one change. Usage: tools/bench_speed.sh "what changed" [extra bench options]
# Appends a block to benchmarks/speed-log.txt.
set -eu
cd "$(dirname "$0")/.."
label="$1"; shift
out=benchmarks/speed-log.txt
[ -f "$out" ] || echo "# Speed after each change of phase 4. Machine: $(tools/machine.sh)" > "$out"
echo "== $label" | tee -a "$out"
for m in 135M-q4 360M-q4; do
  for shape in "--prompt 128 --generate 64" "--prompt 1536 --generate 32"; do
    echo "$m: $(build-release/pocketllm bench $shape --runs 3 "$@" "models/$m.pllm" 2>/dev/null)" | tee -a "$out"
  done
done
