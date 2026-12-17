#!/bin/sh
# Builds and tests every configuration that a phase must pass. Usage: tools/check_all.sh [name...]
# CTEST_ARGS adds arguments to ctest, for example CTEST_ARGS="-E float_model" to leave out the
# slowest test while working on something else.
set -eu
cd "$(dirname "$0")/.."
jobs="$(nproc)"
for cfg in ${*:-release clang asan tsan}; do
  case "$cfg" in
    release) set -- ;;
    clang) set -- -DCMAKE_CXX_COMPILER=clang++ ;;
    asan) set -- -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPLLM_SANITIZE=address,undefined ;;
    tsan) set -- -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPLLM_SANITIZE=thread ;;
    *) echo "unknown configuration $cfg" >&2; exit 2 ;;
  esac
  dir="build-$cfg"
  echo "== $cfg"
  cmake -S . -B "$dir" "$@" >/dev/null
  cmake --build "$dir" -j "$jobs" >"$dir/build.log" 2>&1 || { tail -40 "$dir/build.log"; exit 1; }
  ctest --test-dir "$dir" --output-on-failure ${CTEST_ARGS:-} | grep -vE "^ +Start|^$|Internal ctest|Test project|Label Time|sec\*proc"
done
