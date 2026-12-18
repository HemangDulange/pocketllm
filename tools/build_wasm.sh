#!/bin/sh
# Builds the engine for the browser into web/src/wasm/. Needs an activated Emscripten SDK:
#   git clone https://github.com/emscripten-core/emsdk && emsdk/emsdk install latest
#   emsdk/emsdk activate latest && . emsdk/emsdk_env.sh
# With the argument "test" it also builds and runs the kernel tests in Node.
set -eu
cd "$(dirname "$0")/.."
flags="-std=c++20 -O3 -msimd128 -fwasm-exceptions -ffp-contract=off -Wall -Wextra -Werror -Isrc"
sources="api assistant calibrate chat engine generator json json_schema kernels_avx2 kernels_portable kernels_wasm mapped_file memory model_config model_file quant safetensors sampler thread_pool tokenizer"
mkdir -p build-wasm web/src/wasm
cmake -DINPUT=data/calibration.txt -DOUTPUT=build-wasm/embed_calibration_text.cpp -DNAME=calibration_text -P cmake/embed.cmake
objects=""
for f in $sources wasm; do
  if [ ! -f "build-wasm/$f.o" ] || [ -n "$(find src -newer "build-wasm/$f.o" -name '*.*' | head -1)" ]; then
    em++ $flags -c "src/$f.cpp" -o "build-wasm/$f.o"
  fi
  [ "$f" = wasm ] || objects="$objects build-wasm/$f.o"
done
em++ $flags -c build-wasm/embed_calibration_text.cpp -o build-wasm/embed.o
# 256 MB is a hard limit: the browser refuses to give the module more.
em++ $flags $objects build-wasm/embed.o build-wasm/wasm.o -o web/src/wasm/pocketllm.mjs \
  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node -sALLOW_MEMORY_GROWTH -sINITIAL_MEMORY=16MB -sMAXIMUM_MEMORY=256MB \
  -sMEMORY_GROWTH_GEOMETRIC_STEP=0 -sMEMORY_GROWTH_LINEAR_STEP=1MB -sSTACK_SIZE=1MB -sEXPORTED_RUNTIME_METHODS=ccall,HEAPU8 -sEXPORTED_FUNCTIONS=_free -sFILESYSTEM=0
ls -l web/src/wasm
if [ "${1:-}" = test ]; then
  em++ $flags tests/test_kernels.cpp $objects build-wasm/embed.o -o build-wasm/test_kernels.cjs -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH -sNODERAWFS
  node build-wasm/test_kernels.cjs tests/data models
fi
