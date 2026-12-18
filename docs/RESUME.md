# Resume bullets

Three for each kind of role. Every number is measured and can be found in the file named behind it. The machine was a
2-core Intel Xeon at 2.10 GHz.

## AI engineer

- Built a language model inference engine from scratch in C++20 that runs SmolLM2 (135M and 360M) with token-exact output: 104
  greedy texts of 100 tokens identical to Hugging Face transformers, logits within 0.00012. (`tests/test_float_model.cpp`)
- Implemented calibrated 4-bit quantization (GPTQ-style), which keeps the 360M model within 3.3% of its original perplexity
  at 238 MB instead of 725 MB; llama.cpp's Q4_0 lost 13.8% on the same test. (`benchmarks/final-quality.txt`)
- Added speculative decoding that never changes the output (200 prompts, 60 random seeds) and schema-constrained
  JSON, valid in 1,100 of 1,100 generations. (`tests/test_speculation.cpp`, `tests/test_json_output.cpp`)

## ML infrastructure

- Cut the memory of a 360M-parameter model server to 331 MB at a 2,048-token context, 41% less than llama.cpp's Q4_0 in the
  same benchmark (326.5 against 551.5 MB), with memory-mapped weights and one arena planned before start.
  (`benchmarks/final-memory.txt`, `benchmarks/final-memory-limits.txt`)
- Shipped one engine as a command line program, an OpenAI-compatible streaming server, a Windows program and a WebAssembly
  demo that uses 148 MB in the browser; all give bit-identical results. (`web/tests/demo.mjs`, `tests/test_kernels.cpp`)
- Enforced hard memory limits in tests that fill the whole context in 5 modes and fail above the limit, and ran the code
  under AddressSanitizer, UBSan and ThreadSanitizer. (`tests/test_memory.cpp`, `tools/check_all.sh`)

## C++ and systems

- Wrote AVX2 integer kernels with an interleaved 8-row weight layout, a thread pool and batched prompts that made a
  360M-parameter model 10.6 times faster than the plain float version, with 2 threads (53.5 against 5.0 tokens/s).
  (`benchmarks/speedup.txt`)
- Designed kernels for plain C++, AVX2 and WebAssembly that share one implementation and return the same bits for any
  thread count and batch size, which turns numerical bugs into failing tests. (`src/kernels_impl.h`)
- Built everything on the standard library and system calls only: memory-mapped files, sockets and HTTP, JSON, the
  tokenizer (exact on 301,948 tokens) and a file format with checksums, with no heap allocation per token.
  (`src/`, `tests/test_engine.cpp`)

## Before an interview

Read `docs/INTERNALS.md` first, then `docs/INTERVIEW.md`. Say "on a 2-core cloud machine" when you quote a speed, and run
`Run Benchmark.bat` to know the numbers of your own laptop. If asked how it was made, be open that you built it with
an AI assistant, and show that you can explain every part.
