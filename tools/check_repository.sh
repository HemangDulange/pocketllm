#!/bin/sh
# Fails if the repository history contains a model file or too much reference data.
set -eu
cd "$(dirname "$0")/.."
big=$(git rev-list --objects --all | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' | awk '$1 == "blob" && $2 > 2000000 {print $2, $3}')
[ -z "$big" ] || { echo "files over 2 MB in the history:" >&2; echo "$big" >&2; exit 1; }
built=$(git log --all --name-only --format= | sort -u | grep -E '^(build|models/|web/(dist|embedded|public|node_modules)/|web/src/wasm/)|\.(pllm|safetensors|gguf|exe|dll|o|a|wasm|zip|bundle)$' || true)
[ -z "$built" ] || { echo "build output or models in the history:" >&2; echo "$built" >&2; exit 1; }
size=$(git ls-files -z tests/data data | xargs -0 cat | wc -c)
[ "$size" -lt 5000000 ] || { echo "reference data has $size bytes, the limit is 5 MB" >&2; exit 1; }
echo "ok: no model files or build output in the history, $size bytes of reference data"
