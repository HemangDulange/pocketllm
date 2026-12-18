# PocketLLM

A language model inference engine written from scratch in C++20. It loads real open models
([SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) with 135 and 360 million parameters) and runs
them on an ordinary laptop processor in **150 MB** and **331 MB** of memory, everything included.

**Try it in your browser: <https://hemangdulange.github.io/pocketllm/>** (downloads the 94 MB model after you agree; nothing
you type leaves your device)

No PyTorch, no ggml, no BLAS, no JSON library: only the C++ standard library and the operating system. The same engine
also runs inside a web page.

![Asking a question, then looking at how the model chose one word](docs/demo.gif)

The X-ray view shows the model's real numbers for every word: what else it considered, which earlier words it looked at
(yellow), and its best guess after each of its layers.

## What is inside

- **Exact.** Token ids equal Hugging Face's on 301,948 tokens of WikiText and 12,005 random strings. Logits match
  transformers within 0.00012, and 104 greedy texts of 100 tokens are identical.
- **Small.** 4-bit weights chosen with calibration data, a half-precision cache, and one block of memory that is planned
  before the model loads. `--max-ram` is never exceeded; the context shrinks instead.
- **Fast.** AVX2 kernels chosen at run time, a thread pool, and batched prompts. Plain C++, AVX2 and WebAssembly give the
  same bits, for any number of threads.
- **Smart decoding.** Speculative decoding with a second model or with repeated text, which never changes the output, and
  JSON that always follows a schema.
- **Usable.** A command line program, an OpenAI-style server with a web page, and a demo that runs fully in the browser.

## Results

Measured on an Intel Xeon at 2.10 GHz with 2 cores and 8 GB RAM (a cloud machine). All numbers come from the files in
[`benchmarks/`](benchmarks). Your computer will differ: run `pocketllm bench`.

### Against llama.cpp

Same machine, same models, llama.cpp commit 9f7ebbc, 2 threads, 128 prompt tokens and 64 new ones, median of 5 runs.
Perplexity says how well the model predicts WikiText (lower is better; the original weights reach 19.02 and 14.04 in both
programs).

| 360M model | File | Peak memory, 2,048 tokens | Perplexity | Prompt | Writing |
|---|---|---|---|---|---|
| **PocketLLM q4** | 238.0 MB | **326.5 MB** | 14.51 (+3.3%) | 229.9 tokens/s | 45.7 tokens/s |
| llama.cpp Q4_0, AVX2 | 229.1 MB | 551.5 MB | 15.98 (+13.8%) | 165.1 tokens/s | 38.5 tokens/s |
| llama.cpp Q4_K_M, AVX2 | 270.6 MB | 440.4 MB | 14.38 (+2.4%) | 112.5 tokens/s | 31.1 tokens/s |
| llama.cpp Q4_0, all instructions of this server | 229.1 MB | not measured | 15.98 (+13.8%) | **559.0 tokens/s** | **79.8 tokens/s** |

| 135M model | File | Peak memory, 2,048 tokens | Perplexity | Prompt | Writing |
|---|---|---|---|---|---|
| **PocketLLM q4** | 94.1 MB | **145.5 MB** | 20.34 (+6.9%) | 758.0 tokens/s | 181.7 tokens/s |
| llama.cpp Q4_0, AVX2 | 91.7 MB | 251.2 MB | 23.79 (+25.1%) | 498.5 tokens/s | 115.1 tokens/s |
| llama.cpp Q4_K_M, AVX2 | 105.5 MB | 215.0 MB | 20.08 (+5.6%) | 395.6 tokens/s | 85.3 tokens/s |
| llama.cpp Q4_0, all instructions of this server | 91.7 MB | not measured | 23.79 (+25.1%) | **1456.2 tokens/s** | **345.1 tokens/s** |

**How far behind is PocketLLM?** With everything this server processor offers, including AVX-512, llama.cpp reads prompts
2.4 times and writes 1.7 times as fast (360M model). Limited to AVX2, which is what the laptop that this project is made
for has, PocketLLM was faster here with these two small models. llama.cpp supports hundreds of models, graphics cards and
every kind of processor; PocketLLM supports one model family on x86-64 and WebAssembly.

### Memory

Peak of the whole process with a completely full context of 2,048 tokens, measured by tests that fail above the limit:

| Mode | Measured | Limit |
|---|---|---|
| 135M, 4-bit | 150.2 MB | 200 MB |
| 360M, 4-bit | 331.4 MB | 400 MB |
| Both, for speculative decoding | 477.6 MB | 650 MB |
| Web server with the X-ray view, 360M | 332.9 MB | 400 MB |
| Browser demo, 135M | 148.2 MB | 256 MB |
| Converting the 360M model | 172.7 MB | 300 MB |

### Speed

| 4-bit model | Threads | Prompt of 128 | Writing | First word after a prompt of 512 |
|---|---|---|---|---|
| 135M | 1 | 472.8 tokens/s | 71.1 tokens/s | 1.43 s |
| 135M | 2 | 851.6 tokens/s | 234.5 tokens/s | 0.85 s |
| 360M | 1 | 157.0 tokens/s | 27.2 tokens/s | 3.73 s |
| 360M | 2 | 314.8 tokens/s | 52.2 tokens/s | 2.13 s |

The plain float version of phase 2 wrote 5.0 tokens/s with the 360M model; the 4-bit engine wrote 29.1 with one thread
and 53.5 with two in the same session (`benchmarks/speedup.txt`).

Speculative decoding helps little with these two models, because the small one is only 2.7 times smaller: between 0.97
and 1.23 times the normal speed in automatic mode (`benchmarks/speculation.txt`).

## Try it on Windows

1. Download `pocketllm-windows.zip` from the [latest release](https://github.com/HemangDulange/pocketllm/releases/latest) and unpack it.
2. Double-click `Start Chat.bat`. The chat page opens in your browser.
3. `Run Benchmark.bat` measures your computer and saves the result to `benchmark.txt`.

## Build it yourself

You need Linux with g++ 13 or clang 18, CMake 3.20, Node 22 (for the web page) and curl, about 4 GB of disk space, and 3 GB of free memory for the
tests (the program itself needs far less).

```sh
tools/download_models.sh                     # the original models, 1 GB
cmake -S . -B build-release
cmake --build build-release -j 2
build-release/pocketllm convert models/SmolLM2-360M-Instruct models/360M-q4.pllm
build-release/pocketllm chat models/360M-q4.pllm
build-release/pocketllm serve --open models/360M-q4.pllm
```

Converting takes a few minutes, because the model reads a calibration text first. `pocketllm --help` lists all options.

Run all tests (about an hour on 2 cores; it converts the models it needs first):

```sh
ctest --test-dir build-release --output-on-failure
```

Other builds:

```sh
tools/check_all.sh clang asan tsan           # clang, AddressSanitizer + UBSan, ThreadSanitizer
pip install --break-system-packages ziglang==0.17.1
tools/build_windows.sh                       # Windows programs in build-windows/
```

The web page is in `web/` (Vite, React, TypeScript) and is built together with the program. To test it in Chrome:

```sh
node web/tests/embedded.mjs build-release/pocketllm models/135M-q4.pllm
```

The browser demo needs the [Emscripten SDK](https://github.com/emscripten-core/emsdk) 7.0.5; `.github/workflows/pages.yml`
has every step.

## Use it from a program

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Describe Rome."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": {
    "type": "object",
    "properties": {"name": {"type": "string"}, "country": {"type": "string"}},
    "required": ["name", "country"]}}}
}'
```

`"stream": true` sends tokens one by one, and `"xray": true` adds the numbers behind each of them.

## How it works

![Architecture](docs/architecture.svg)

- [docs/INTERNALS.md](docs/INTERNALS.md) explains every step from text to the next word in simple terms.
- [DECISIONS.md](DECISIONS.md) lists the design decisions with their reasons.
- [PROGRESS.md](PROGRESS.md) shows how each part was verified.

## Limits

- Only SmolLM2 and models with exactly the same structure and tokenizer rules.
- Small models make many mistakes. This project is about the engine, not about knowing facts.
- The numbers above are from a cloud machine with 2 cores. On GitHub's Windows Server 2025
  machine the Windows program passes its tests and peaks at 149.7 MB (135M), 330.3 MB (360M) and 476.6 MB (both)
  with a full context (`benchmarks/windows-memory.txt`).

## Licence

MIT, see [LICENSE](LICENSE). The SmolLM2 models are by Hugging Face under the Apache License 2.0. Other sources are listed
in [licenses/README.md](licenses/README.md).
