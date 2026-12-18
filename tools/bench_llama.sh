#!/bin/sh
# Compares PocketLLM with llama.cpp on the same machine, models and text.
# Usage: tools/bench_llama.sh speed|memory|quality GGUF_DIR LLAMA_AVX2_BIN [LLAMA_NATIVE_BIN]
#   GGUF_DIR holds 135M-Q4_0.gguf, 135M-Q4_K_M.gguf, 135M-Q8_0.gguf, 135M-f16.gguf and the same for 360M.
# MODELS, ITEMS and LLAMA_ITEMS select a part, to split up long runs.
# Appends to benchmarks/final-speed.txt, final-memory.txt or final-quality.txt.
set -eu
cd "$(dirname "$0")/.."
what="$1"; gguf="$2"; avx2="$3"; native="${4:-}"
out="benchmarks/final-$what.txt"
[ -f "$out" ] || echo "# Machine: $(tools/machine.sh)" > "$out"
pocket=build-release/pocketllm
median() { sort -n | awk '{a[NR]=$1} END {printf "%.1f", a[int((NR+1)/2)]}'; }

# One measurement: prints "prompt generation" in tokens per second.
ours() { $pocket bench --runs 1 --prompt "$2" --generate "$3" --threads "$4" "models/$1-q4.pllm" 2>/dev/null | sed 's/prompt \([0-9.]*\) tokens\/s, generation \([0-9.]*\).*/\1 \2/'; }
theirs() { # binary folder, gguf file, prompt, generate, threads
  LD_LIBRARY_PATH="$1" "$1/llama-bench" -m "$2" -p "$3" -n "$4" -t "$5" -r 1 -o jsonl 2>/dev/null |
    sed -n 's/.*"n_prompt": \([0-9]*\).*"avg_ts": \([0-9.]*\).*/\1 \2/p' | awk '$1 > 0 {a = $2} $1 == 0 {b = $2} END {if (!a || !b) exit 1; printf "%.1f %.1f\n", a, b}'
}

case "$what" in
speed)
  for model in ${MODELS:-135M 360M}; do
    for shape in "128 64 1" "128 64 2" "1536 32 2"; do
      set -- $shape
      work=$(mktemp -d)
      # Five rounds, all programs in turn, so that a slow moment of the machine hits everybody.
      for round in 1 2 3 4 5; do
        ours $model "$1" "$2" "$3" >> "$work/PocketLLM_q4"
        theirs "$avx2" "$gguf/$model-Q4_0.gguf" "$1" "$2" "$3" >> "$work/llama.cpp_Q4_0_(AVX2)"
        theirs "$avx2" "$gguf/$model-Q4_K_M.gguf" "$1" "$2" "$3" >> "$work/llama.cpp_Q4_K_M_(AVX2)"
        [ -z "$native" ] || theirs "$native" "$gguf/$model-Q4_0.gguf" "$1" "$2" "$3" >> "$work/llama.cpp_Q4_0_(native)"
      done
      for f in "$work"/*; do
        name=$(basename "$f" | sed 's/_(/ (/; s/^llama.cpp_/llama.cpp /; s/^PocketLLM_/PocketLLM /')
        written="generation $(awk '{print $2}' "$f" | median) tokens/s"
        # llama-bench always generates from an empty context, so after a long prompt the numbers cannot be compared.
        case "$name$1" in llama*1536) written="generation not measured at this length" ;; esac
        echo "$model, $1 prompt + $2 new tokens, $3 threads: $name: prompt $(awk '{print $1}' "$f" | median) tokens/s, $written (median of 5)"
      done | tee -a "$out"
      rm -rf "$work"
    done
  done ;;
memory)
  # Highest resident memory of a whole process that fills a context of 2048 tokens.
  peak() {
    "$@" >/dev/null 2>&1 &
    pid=$!; high=0
    while kill -0 $pid 2>/dev/null; do
      now=$(awk '/VmHWM/ {print $2}' "/proc/$pid/status" 2>/dev/null || true)
      [ -z "$now" ] || high=$now
      sleep 0.05
    done
    echo "$high" | awk '{printf "%.1f MB", $1 * 1024 / 1e6}'
  }
  export LD_LIBRARY_PATH="$avx2"
  for model in 135M 360M; do
    echo "$model: PocketLLM q4: $(peak $pocket bench --runs 1 --prompt 2000 --generate 48 --context 2048 models/$model-q4.pllm)" | tee -a "$out"
    for q in Q4_0 Q4_K_M; do
      echo "$model: llama.cpp $q: $(peak "$avx2/llama-bench" -m "$gguf/$model-$q.gguf" -p 0 -n 0 -pg 2000,48 -t 2 -r 1)" | tee -a "$out"
    done
  done ;;
quality)
  # Same text, same windows of 512 tokens, scoring the second half of each, as llama-perplexity does.
  chunks=${CHUNKS:-24}
  for item in ${ITEMS:-135M-float 135M-q8 135M-q4 360M-float 360M-q8 360M-q4}; do
    echo "PocketLLM $item ($(stat -c %s models/$item.pllm | awk '{printf "%.1f MB", $1/1e6}')): $($pocket bench --perplexity tests/data/wikitext2-test.txt --tokens $((chunks * 512)) --window 512 --score-from 256 models/$item.pllm | sed 's/.*perplexity \([0-9.]*\) over.*/\1/')" | tee -a "$out"
  done
  for item in ${LLAMA_ITEMS:-135M-f16 135M-Q8_0 135M-Q4_0 135M-Q4_K_M 360M-f16 360M-Q8_0 360M-Q4_0 360M-Q4_K_M}; do
    echo "llama.cpp $item ($(stat -c %s "$gguf/$item.gguf" | awk '{printf "%.1f MB", $1/1e6}')): $(LD_LIBRARY_PATH="$avx2" "$avx2/llama-perplexity" -m "$gguf/$item.gguf" -f tests/data/wikitext2-test.txt -c 512 -b 512 -t 2 --chunks $chunks 2>&1 | sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p')" | tee -a "$out"
  done ;;
esac
