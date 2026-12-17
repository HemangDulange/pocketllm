#!/bin/sh
# Downloads the original SmolLM2 weights and tokenizers (Apache 2.0) into models/.
# Usage: tools/download_models.sh [135M|360M|all]
set -eu
cd "$(dirname "$0")/.."
which="${1:-all}"
[ "$which" = all ] && which="135M 360M"
for size in $which; do
  dir="models/SmolLM2-$size-Instruct"
  mkdir -p "$dir"
  for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
    if [ ! -s "$dir/$file" ]; then
      echo "downloading $size $file"
      curl -fL --retry 4 -sS -o "$dir/$file.part" \
        "https://huggingface.co/HuggingFaceTB/SmolLM2-$size-Instruct/resolve/main/$file"
      mv "$dir/$file.part" "$dir/$file"
    fi
  done
done
