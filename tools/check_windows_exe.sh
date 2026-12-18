#!/bin/sh
# Fails if a Windows executable contains AVX-512 instructions, which the target laptop cannot run.
# Usage: tools/check_windows_exe.sh program.exe
set -eu
# AVX-512 shows up as 512-bit registers (zmm), mask registers (k0-k7) or registers 16 to 31.
pattern='%zmm|%k[0-7]|%[xy]mm(1[6-9]|2[0-9]|3[01])'
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
# First make sure that the search works at all, on a tiny program that does use AVX-512.
echo '#include <immintrin.h>
__m512 f(__m512 a, __m512 b) { return _mm512_mask_add_ps(a, 5, a, b); }' > "$work/a.cpp"
g++ -mavx512f -O1 -c "$work/a.cpp" -o "$work/a.o"
objdump -d "$work/a.o" | grep -qE "$pattern" || { echo "the check itself is broken" >&2; exit 2; }
objdump -d "$1" > "$work/list"
lines=$(wc -l < "$work/list")
[ "$lines" -gt 10000 ] || { echo "could not disassemble $1" >&2; exit 2; }
if grep -E "$pattern" "$work/list" | head -5 | grep .; then echo "FAILED: $1 contains AVX-512 instructions" >&2; exit 1; fi
grep -q '%ymm' "$work/list" || { echo "FAILED: $1 has no AVX2 kernels" >&2; exit 1; }
echo "ok: no AVX-512 in $lines lines of $1"
