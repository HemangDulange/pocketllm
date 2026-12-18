#!/bin/sh
# Builds pocketllm-windows.zip. Needs models/135M-q4.pllm and models/360M-q4.pllm (see README).
set -eu
cd "$(dirname "$0")/.."
tools/build_windows.sh pocketllm
tools/check_windows_exe.sh build-windows/pocketllm.exe
for m in 135M-q4 360M-q4; do build-release/pocketllm inspect --verify "models/$m.pllm" | tail -1; done
out="build-windows/PocketLLM"
rm -rf "$out" pocketllm-windows.zip
mkdir -p "$out/models" "$out/licenses"
cp build-windows/pocketllm.exe release/* "$out/"
cp models/135M-q4.pllm models/360M-q4.pllm "$out/models/"
cp licenses/* "$out/licenses/"
cp LICENSE "$out/licenses/PocketLLM-MIT.txt"
(cd build-windows && python3 -m zipfile -c ../pocketllm-windows.zip PocketLLM)
ls -l pocketllm-windows.zip
