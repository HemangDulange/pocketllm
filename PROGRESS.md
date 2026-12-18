# Progress

- [x] Phase 1: Loading and tokenizer
- [x] Phase 2: Float model
- [x] Phase 3: Compression and memory
- [x] Phase 4: Speed
- [x] Phase 5: Smart decoding
- [x] Phase 6: App
- [x] Phase 7: Browser demo
- [x] Phase 8: Finish

## How to check everything

    tools/download_models.sh      # 1 GB, once
    tools/check_all.sh            # g++, clang, ASan+UBSan, TSan
    tools/build_windows.sh        # cross-build, needs: pip install ziglang
    tools/check_windows_exe.sh build-windows/pocketllm.exe
    node web/tests/embedded.mjs build-release/pocketllm models/135M-q4.pllm

Browser demo (needs the Emscripten SDK, see `tools/build_wasm.sh`):

    tools/build_wasm.sh test
    node web/split-model.mjs models/135M-q4.pllm web/public/model
    cd web && npm run build:demo && node tests/demo.mjs ../build-release/pocketllm ../models/135M-q4.pllm

## Phase 1 evidence

- 301,948 token ids of the full wikitext-2 test split match Hugging Face exactly (`test_tokenizer`).
- 12,005 random and hand-picked Unicode strings and 132 chats match exactly; decoding gives the input back.
- Damaged files: every truncation and 4,000 random corruptions of a safetensors file, 200,000 JSON
  mutations, and 13 kinds of broken tokenizer.json all end in a clean `pllm::Error`.

## Phase 2 evidence

- `test_float_model`: 52 prompts per model against transformers 5.27 float32. Largest logit difference 6.7e-5 (135M)
  and 1.2e-4 (360M); all 104 greedy continuations of 100 tokens are identical; cached and uncached runs give the same bits.
- `test_sampler`: temperature, top-k and top-p distributions equal those of transformers' own classes.
- Baseline speed (`bench_float`, 1 thread, 2-core Intel Xeon 2.10 GHz cloud machine): 135M 52.7 prompt and 13.7 generated
  tokens/s; 360M 17.9 and 4.5 tokens/s.

## Phase 3 evidence

Measured on the 2-core Intel Xeon 2.10 GHz cloud machine (updated in phase 4). Perplexity: first 6,138 predictions of the
wikitext-2 test split in windows of 1,024 tokens (`benchmarks/quality.txt`). Peak memory: whole process with a
completely full context (`test_memory`).

| Model | Format | File | Peak memory | Context | Perplexity | Against float |
|---|---|---|---|---|---|---|
| 135M | float | 269.9 MB | 307.7 MB | 1024 | 21.33 | |
| 135M | 8-bit | 143.9 MB | 194.6 MB | 1824 | 21.46 | +0.6% |
| 135M | 4-bit | 94.1 MB | 150.0 MB | 2048 | 22.94 | +7.6% |
| 360M | float | 724.6 MB | 781.1 MB | 1024 | 16.34 | |
| 360M | 8-bit | 385.5 MB | 478.8 MB | 2048 | 16.36 | +0.1% |
| 360M | 4-bit | 238.0 MB | 331.2 MB | 2048 | 17.03 | +4.2% |

- Both 4-bit models together: 477.4 MB (limit 650). Converting the 360M model to 4 bits: 172.7 MB (limit 300).
- `test_engine`: no heap allocation while generating; batch sizes 1 to 64 give the same bits; long chats keep the system prompt.
- `test_kernels`: portable and AVX2 kernels give the same bits for 200 random inputs.
- The Windows build passes the same tests under wine, including the memory limits (153.2 MB and 334.4 MB).

## Phase 4 evidence

Same machine, `benchmarks/speedup.txt` (64 prompt and 32 generated tokens):

| 360M model | Prompt | Generation |
|---|---|---|
| Phase 2 float version, 1 thread | 17.6 tokens/s | 5.0 tokens/s |
| 4-bit, 1 thread | 162.2 tokens/s | 29.1 tokens/s (5.8x) |
| 4-bit, 2 threads | 282.8 tokens/s | 53.5 tokens/s (10.6x) |

- Every change with numbers before and after: `benchmarks/speed-log.txt`.
- `test_kernels`: AVX2 and portable results are bit-identical. `test_engine`: so are results for 1, 2, 3 and 8 threads
  and for batches of 1, 2, 7, 32 and 64 tokens.
- The Windows exe has no AVX-512 instructions (`tools/check_windows_exe.sh`) and passes the kernel and thread tests under wine.

## Phase 5 evidence

- `test_speculation greedy`: 200 prompts x 32 tokens, the same output with draft, lookup and without (auto: 40 prompts).
- `test_speculation sampled`: 60 seeds give exactly the same text as normal sampling; over 1,500 seeds the second token
  follows the exact distribution (chi-square 15.1 for 29 groups, expected about 28).
- `test_json_output`: 1,100 generations over 20 schemas all parse and validate with an independent validator; 108 of them
  hit the token limit and were completed. `test_json_schema`: 500 random walks without a model.
- `benchmarks/speculation.txt` (360M with the 135M draft, 2 threads): the draft alone ranges from 0.78x (question, sampled)
  to 1.32x (code, greedy); auto ranges from 0.97x to 1.23x. Speculation is a small gain here, because the 135M model is
  only 2.7 times smaller than the 360M model.

## Phase 6 evidence

- `test_cli` runs chat, serve, convert, bench and inspect as a user would; `test_server` covers every address, 30 kinds of
  bad requests, streaming, JSON schemas, seeds, waiting clients and a client that leaves.
- `test_xray`: attention within 0.0003 and probabilities within 0.0007 of transformers. `test_server` recomputes every X-ray
  number that the endpoint sends with a second engine; `web/tests/embedded.mjs` compares the page with what was sent.
- `test_app_memory`, web server with X-ray and a full context of 2,048 tokens: 151.8 MB (135M) and 332.9 MB (360M); Windows
  build under wine: 167.0 MB and 348.2 MB. Limits: 200 and 400 MB.
- Looked at desktop and phone screenshots in both themes. Fixed: unreadable half-strength highlights in the dark theme,
  "istant" in front of older replies, the last line hidden behind the input.
- The Windows exe (1.4 MB) builds, has no AVX-512 and passes `test_cli` and `test_server` under wine.

## Phase 7 evidence

- `web/tests/demo.mjs` in Chrome 158: the download asks first and shows 94 MB, survives a failed piece, shows progress; chat,
  X-ray and Stop work; a second visit loads no model data; a damaged cached piece is replaced.
- Greedy replies and every X-ray number are equal to the portable native build for three prompts.
- WebAssembly memory with a completely full context of 2,048 tokens: 148.2 MB (limit 256 MB, enforced by the module).
- `tools/build_wasm.sh test`: the WebAssembly kernels give the same bits as the portable ones.
- Speed in Node on the cloud machine (`benchmarks/wasm.txt`): 41.9 tokens/s, 8.8 tokens/s with X-ray.

## Phase 8 evidence

- A fresh clone in a temporary folder, following only the README: builds, chats, and passes all 27 tests in 46 minutes on
  2 cores, including all memory limits. Its web page, browser demo and Windows steps pass too, and it converts both models
  to exactly the same bytes. (The original model files were copied in instead of downloaded a second time.)
- The final Windows build under wine: 158.5 MB (135M), 339.7 MB (360M), 490.9 MB (both); with web server and X-ray 166.8 MB
  and 348.1 MB. `Start Chat.bat` and `Run Benchmark.bat` were run under wine.
- Benchmarks against llama.cpp are in `benchmarks/final-*.txt`, results in the README.

## Shipped on 2026-12-18

- Pushed to https://github.com/HemangDulange/pocketllm. All 27 tests passed here before the push (49 minutes).
- The workflows Tests (Linux, ASan, TSan, real Windows) and Browser demo passed on the first push. Release was started by
  hand as a test without a tag and built the zip; attaching it to a published release has not run yet.
- Real Windows: all its tests pass; peaks are in `benchmarks/windows-memory.txt`.
- `web/tests/live.mjs` against https://hemangdulange.github.io/pocketllm/ in Chrome: download, chat, 148.2 MB, second visit
  without a download, no request to any other host.
- The built web page was removed from the repository and from the unpublished history; CMake builds it now.
- Open: the results of the author's laptop (`Run Benchmark.bat`) are not in the README or the resume bullets yet.

## Notes for next session

- Reference data comes from `tools/make_tokenizer_reference.py`. Use the raw tokenizer.json as truth,
  not transformers' AutoTokenizer (see DECISIONS.md).
- `test_float_model` takes about 22 minutes in release mode; run it when float_model, sampler or the loader change.
- `pocketllm-windows.zip` (317 MB) is built by `tools/make_release.sh`; it is not in the repository.
