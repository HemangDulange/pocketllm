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
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_link_options(-static)  # one file that runs anywhere and needs less memory
endif()

# pllm_embed(name file): compiles a file into the program; embedded.h declares the function `name`.
function(pllm_embed name file)
  add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/embed_${name}.cpp
    COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_SOURCE_DIR}/${file} -DOUTPUT=${CMAKE_BINARY_DIR}/embed_${name}.cpp -DNAME=${name}
            -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
    DEPENDS ${CMAKE_SOURCE_DIR}/${file} ${CMAKE_SOURCE_DIR}/cmake/embed.cmake VERBATIM)
endfunction()
pllm_embed(calibration_text data/calibration.txt)

# The web page is built from web/ with Node whenever its sources change.
set(PLLM_PAGE ${CMAKE_SOURCE_DIR}/web/embedded/index.html)
find_program(NPM npm)
if(NPM)
  file(GLOB PLLM_PAGE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/web/src/*.ts ${CMAKE_SOURCE_DIR}/web/src/*.tsx ${CMAKE_SOURCE_DIR}/web/src/*.css)
  add_custom_command(OUTPUT ${PLLM_PAGE}
    COMMAND ${NPM} ci --no-audit --no-fund
    COMMAND ${NPM} run build:embedded
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/web
    DEPENDS ${PLLM_PAGE_SOURCES} ${CMAKE_SOURCE_DIR}/web/index.html ${CMAKE_SOURCE_DIR}/web/vite.config.ts ${CMAKE_SOURCE_DIR}/web/package-lock.json
    COMMENT "Building the web page" VERBATIM)
elseif(NOT EXISTS ${PLLM_PAGE})
  message(FATAL_ERROR "The web page has to be built first, which needs Node 22 or newer (https://nodejs.org).")
endif()
pllm_embed(web_page web/embedded/index.html)

add_library(pocketllm_core STATIC
  ${CMAKE_BINARY_DIR}/embed_calibration_text.cpp
  ${CMAKE_BINARY_DIR}/embed_web_page.cpp
  src/api.cpp
  src/args.cpp
  src/assistant.cpp
  src/calibrate.cpp
  src/chat.cpp
  src/engine.cpp
  src/float_model.cpp
  src/generator.cpp
  src/json.cpp
  src/json_schema.cpp
  src/kernels_avx2.cpp
  src/kernels_portable.cpp
  src/kernels_wasm.cpp
  src/mapped_file.cpp
  src/memory.cpp
  src/model_config.cpp
  src/model_file.cpp
  src/perplexity.cpp
  src/quant.cpp
  src/safetensors.cpp
  src/sampler.cpp
  src/server.cpp
  src/socket.cpp
  src/speed.cpp
  src/thread_pool.cpp
  src/tokenizer.cpp
)
target_include_directories(pocketllm_core PUBLIC src)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  # Only this file may use AVX2; the program checks the CPU before calling into it.
  set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c")
endif()

if(WIN32)
  target_link_libraries(pocketllm_core PUBLIC shell32 ws2_32)
endif()

add_executable(pocketllm src/main.cpp)
target_link_libraries(pocketllm PRIVATE pocketllm_core)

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
pllm_test(test_kernels unit)
pllm_test(test_sampler unit)
pllm_test(test_thread_pool unit)
pllm_test(test_tokenizer model)
pllm_test(test_json_schema model)
pllm_test(test_real_files model)
pllm_test(test_model_file model)
pllm_test(test_float_model model 135M 360M)

# Converts the downloaded models to models/*.pllm if needed. Takes minutes the first time.
pllm_test(prepare_models model)
set_tests_properties(prepare_models PROPERTIES FIXTURES_SETUP converted)
pllm_test(test_engine model)
pllm_test(test_speculation model greedy sampled)
pllm_test(test_json_output model)
pllm_test(test_xray model)
pllm_test(test_server model)
add_executable(test_cli tests/test_cli.cpp)
target_link_libraries(test_cli PRIVATE pocketllm_core)
if(NOT PLLM_SANITIZE)
  add_test(NAME test_cli COMMAND test_cli ${PLLM_DATA} ${PLLM_MODELS} $<TARGET_FILE:pocketllm>)
  set_tests_properties(test_cli PROPERTIES LABELS model TIMEOUT 900 FIXTURES_REQUIRED converted)
endif()
set_tests_properties(test_engine test_speculation_greedy test_speculation_sampled test_json_output test_xray test_server PROPERTIES FIXTURES_REQUIRED converted)
# Sanitizers use a lot of memory themselves, so limits are only tested without them, and so is quality,
# which is about numbers and not about code paths.
if(NOT PLLM_SANITIZE)
  pllm_test(test_memory model 135M-q4 135M-q8 360M-q4 both-q4 360M-q8)
  pllm_test(test_app_memory model 135M 360M)
  set_tests_properties(test_app_memory_135M test_app_memory_360M PROPERTIES FIXTURES_REQUIRED converted)
  pllm_test(test_quality model)
  set_tests_properties(test_quality PROPERTIES FIXTURES_REQUIRED converted)
  foreach(mode 135M-q4 135M-q8 360M-q4 both-q4 360M-q8)
    set_tests_properties(test_memory_${mode} PROPERTIES FIXTURES_REQUIRED converted)
  endforeach()
endif()

add_executable(bench_float tests/bench_float.cpp)
target_link_libraries(bench_float PRIVATE pocketllm_core)
