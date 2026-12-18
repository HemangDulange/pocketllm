#!/bin/sh
# Collects the peak memory of every mode from the memory tests into benchmarks/final-memory-limits.txt.
set -eu
cd "$(dirname "$0")/.."
out=benchmarks/final-memory-limits.txt
echo "# Whole process, context of 2048 tokens completely full. Machine: $(tools/machine.sh)" > "$out"
for mode in 135M-q4 360M-q4 both-q4 135M-q8 360M-q8; do build-release/test_memory tests/data models $mode | grep "measured peak" | tee -a "$out"; done
for m in 135M 360M; do build-release/test_app_memory tests/data models $m | grep "measured peak" | sed 's/with X-ray/web server with X-ray/' | tee -a "$out"; done
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
for m in 135M 360M; do echo "converting $m to q4: $(build-release/pocketllm convert models/SmolLM2-$m-Instruct "$tmp/m.pllm" 2>/dev/null | grep peak), limit 300 MB" | tee -a "$out"; done
