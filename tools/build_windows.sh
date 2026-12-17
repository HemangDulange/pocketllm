#!/bin/sh
# Cross-compiles for 64-bit Windows with the zig compiler (pip install ziglang).
# Usage: tools/build_windows.sh [cmake target...]
set -eu
cd "$(dirname "$0")/.."
mkdir -p build-windows/bin
for tool in c++ ar ranlib; do
  printf '#!/bin/sh\nexec python3 -m ziglang %s "$@"\n' "$tool" > "build-windows/bin/zig-$tool"
  chmod +x "build-windows/bin/zig-$tool"
done
bin="$PWD/build-windows/bin"
cmake -S . -B build-windows -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=AMD64 \
  -DCMAKE_CXX_COMPILER="$bin/zig-c++" -DCMAKE_CXX_COMPILER_TARGET=x86_64-windows-gnu \
  -DCMAKE_AR="$bin/zig-ar" -DCMAKE_RANLIB="$bin/zig-ranlib" \
  -DCMAKE_CXX_FLAGS="-mcpu=x86_64" -DCMAKE_EXE_LINKER_FLAGS="-static -s" >/dev/null
if [ $# -gt 0 ]; then cmake --build build-windows -j "$(nproc)" --target "$@"; else cmake --build build-windows -j "$(nproc)"; fi
