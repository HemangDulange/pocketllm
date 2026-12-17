cmake_minimum_required(VERSION 3.20)
project(pocketllm CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O2 -g")

set(PLLM_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. address,undefined or thread")
# -ffp-contract=off: never fuse a*b+c behind our back, so every build rounds the same way.
add_compile_options(-Wall -Wextra -Werror -ffp-contract=off)
if(PLLM_SANITIZE)
  add_compile_options(-fsanitize=${PLLM_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${PLLM_SANITIZE})
endif()

add_library(pocketllm_core STATIC
  src/float_model.cpp
  src/json.cpp
  src/mapped_file.cpp
  src/model_config.cpp
  src/safetensors.cpp
  src/sampler.cpp
  src/tokenizer.cpp
)
target_include_directories(pocketllm_core PUBLIC src)

enable_testing()
set(PLLM_DATA "${CMAKE_SOURCE_DIR}/tests/data")
set(PLLM_MODELS "${CMAKE_SOURCE_DIR}/models")
# Every test is an executable in tests/, run as: test <data dir> <models dir> [argument]. Extra
# arguments to pllm_test register the test once for each of them.
# label "unit" needs only the repository, "model" also needs tools/download_models.sh.
function(pllm_test name label)
  add_executable(${name} tests/${name}.cpp)
  target_link_libraries(${name} PRIVATE pocketllm_core)
  if(ARGN)
    foreach(arg ${ARGN})
      # Both models run the same code; under ThreadSanitizer the larger one would take an hour.
      if(PLLM_SANITIZE STREQUAL "thread" AND arg STREQUAL "360M")
        continue()
      endif()
      add_test(NAME ${name}_${arg} COMMAND ${name} ${PLLM_DATA} ${PLLM_MODELS} ${arg})
      set_tests_properties(${name}_${arg} PROPERTIES LABELS ${label} TIMEOUT 3000)
    endforeach()
  else()
    add_test(NAME ${name} COMMAND ${name} ${PLLM_DATA} ${PLLM_MODELS})
    set_tests_properties(${name} PROPERTIES LABELS ${label} TIMEOUT 3000)
  endif()
  # Sanitizers make the model about ten times slower, so there the long comparisons use fewer
  # prompts. The code paths are the same, and release builds always run everything.
  if(PLLM_SANITIZE)
    target_compile_definitions(${name} PRIVATE PLLM_FEWER_PROMPTS)
  endif()
endfunction()

pllm_test(test_json unit)
pllm_test(test_safetensors unit)
pllm_test(test_sampler unit)
pllm_test(test_tokenizer model)
pllm_test(test_real_files model)
pllm_test(test_float_model model 135M 360M)

add_executable(bench_float tests/bench_float.cpp)
target_link_libraries(bench_float PRIVATE pocketllm_core)
