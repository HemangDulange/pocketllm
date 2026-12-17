Build PocketLLM a language model inference engine written from scratch in C++20. It loads real open models (SmolLM2-135M-Instruct and SmolLM2-360M-Instruct) and runs them on an ordinary laptop CPU with very little RAM. This is a resume project, so proven correctness, low memory and honest measured numbers matter more than feature count.

STANDING RULES (apply to every message in this chat)
- I am asleep. Never ask me a question or wait for approval. Make a sensible choice and log it in DECISIONS.md with a one-line reason.
- Work in a folder called pocketllm inside your working directory. Do not use my computer, GitHub pushes or any connector until I send the Ship it prompt. Commit locally with git on branch main, in small commits.
- First action save this whole message as SPEC.md, and create PROGRESS.md with a checkbox for each of the 8 phases.
- Do ONE phase per message. Start each message by reading SPEC.md, PROGRESS.md and DECISIONS.md and running the full tests. Fix failures before adding anything.
- A phase is done only when its Done when checks pass, the build has zero warnings with -Wall -Wextra -Werror, and tests pass under AddressSanitizer and UndefinedBehaviorSanitizer (plus ThreadSanitizer for threaded code). Never delete, skip or weaken a test to get a pass.
- The engine uses only the C++ standard library and operating system calls. No PyTorch, ggml, BLAS or JSON library. Python, torch and transformers are allowed only in tools to create reference data.
- No API keys, paid services or GPU. No placeholders, TODOs or stub functions in finished phases.
- Never commit model files. Keep committed reference data under 5 MB in total.
- Never invent a number. Every figure in the docs must come from a committed benchmark or test and name the machine it ran on. If a target is missed, report the real number.
- Run one heavy process at a time. Keep each foreground command under 9 minutes and split longer jobs.
- End each phase by updating PROGRESS.md (including Notes for next session), committing, and sending me a git bundle named pocketllm-phase-N.bundle as a backup. Keep the closing message to 3 lines.

TARGET LAPTOP
Windows 10, AMD Ryzen 5 4500U (6 cores, AVX2 and FMA, NO AVX-512), 8 GB RAM, no GPU. The workspace CPU does have AVX-512, so never use -march=native. Build for baseline x86-64, choose AVX2 at runtime, and add a test that the Windows exe contains no AVX-512 instructions.

MEMORY LIMITS (hard requirements, tested from phase 3 onward)
- Peak memory for the whole process, counting mapped model pages, at 2048 tokens of context 135M model 200 MB, 360M model 400 MB, both loaded for speculative decoding 650 MB.
- Converting a model must stay under 300 MB by streaming one tensor at a time.
- Map weights read-only from disk. Allocate all working memory once at startup from a planned arena, with no heap allocation per token.
- A --max-ram option, default 700 MB. Print the memory plan before loading. If it does not fit, shrink the context and say so, or stop with a clear message. Never go over.
- When the context is full, drop the oldest turns but keep the system prompt.
- A memory test runs each mode to a full context, measures the real peak, and fails if it is over the limit.

TOOLCHAIN (already confirmed to work in this kind of workspace)
- g++ 13, clang 18, cmake. Models download with curl from httpshuggingface.coHuggingFaceTBSmolLM2-360M-Instructresolvemain and the 135M equivalent (config.json, tokenizer.json, model.safetensors in bfloat16).
- Windows exe pip install --break-system-packages ziglang, then python3 -m ziglang c++ -target x86_64-windows-gnu
- Browser git clone httpsgithub.comemscripten-coreemsdk, then .emsdk install latest and .emsdk activate latest.
- Reference pip install --break-system-packages torch transformers pyarrow (use the CPU build of torch if reachable).
- Quality test text wikitext-2-raw-v1 test split from httpshuggingface.codatasetsSalesforcewikitext
- Web Vite + React + TypeScript, hand-written CSS. Browser tests Playwright using the installed google-chrome with --no-sandbox.

PHASES
1. Loading and tokenizer. Safetensors reader, small JSON parser, the byte-level BPE tokenizer, chat template, and the tools script that creates reference data.
   Done when token ids match the Hugging Face tokenizer exactly on the full wikitext test split plus at least 10,000 random Unicode strings, decoding round-trips, and corrupt model files give clean errors.
2. Float model. Embeddings, RMSNorm, rotary positions, grouped-query attention, SwiGLU, KV cache, and greedy, temperature, top-k and top-p sampling.
   Done when for both models on at least 50 prompts, logits match the transformers float32 reference within a small tolerance you justify in DECISIONS.md, 100-token greedy outputs are identical, and cached and uncached runs agree.
3. Compression and memory. Own model file format, 8-bit and 4-bit block quantization, half-precision KV cache, memory mapping, the arena and everything in MEMORY LIMITS.
   Done when all memory tests pass, and a table reports size, peak memory and perplexity for float, 8-bit and 4-bit. 4-bit perplexity should be within 10% of float. If not, improve the method, for example by keeping sensitive tensors at 8-bit, while staying inside the limits.
4. Speed. AVX2 kernels with a portable fallback, chosen at runtime; a thread pool; cache blocking; batched prompt processing. Profile first and record each change with before and after.
   Done when AVX2 and portable kernels agree within a tested tolerance, results do not depend on thread count or batch size, and 4-bit 360M runs at least 5 times faster than the phase 2 float version on the same machine.
5. Smart decoding. Speculative decoding with the 135M model as the draft, a second method that guesses from repeated text in the context, reuse of the cached prompt between turns, and JSON-schema output that is always valid.
   Done when greedy speculative output is identical to normal output on at least 200 prompts, sampled output passes a statistical test against normal sampling, and at least 1,000 generations across varied schemas all parse and validate. Report honestly when speculation is slower, and turn it on only where it helps.
6. App. Commands pocketllm chat, serve, convert, bench and inspect. serve runs a small built-in web server on 127.0.0.1 with a streaming OpenAI-style chat endpoint and an embedded web page. The page has a chat plus an X-ray view showing, for each generated token, the top candidates and their probabilities, attention to earlier words, each layer's best guess so far, time per token, and a live RAM meter. Give it a distinctive design, dark and light themes, and a usable phone layout.
   Done when end-to-end tests cover every command and the endpoint, X-ray values match the engine's real numbers, the X-ray view stays inside the memory limits, you have looked at desktop and phone screenshots and fixed what looks wrong, and the Windows exe builds.
7. Browser demo. The same engine compiled to WebAssembly with SIMD, single-threaded, running the 4-bit 135M model fully in the browser with the X-ray view. Serve the model in 10 MB pieces, load them straight into WebAssembly memory, show progress, and cache them for the next visit. Ask before downloading and show the size. Run in a Web Worker. Limit WebAssembly memory to 256 MB.
   Done when Playwright tests pass for download, chat, X-ray, reload from cache and the memory limit, and greedy output matches the portable native build.
8. Finish. Benchmarks for both models tokens per second for prompts and generation, time to first token, peak memory, quality against size, thread scaling, and llama.cpp on the same machine and models as an honest reference, including how far behind PocketLLM is. Then write a README with a demo GIF, architecture diagram and results table; docsINTERNALS.md explaining every step simply, from text to tokens to attention to the next word; docsINTERVIEW.md with 30 likely questions and answers tied to specific files; docsRESUME.md with 3 bullets each for AI engineer, ML infrastructure and C++systems roles, using only measured numbers; GitHub Actions for tests on Linux and Windows; a Pages workflow that downloads and converts the 135M model during the build and deploys the demo at base path pocketllm; a release workflow that attaches pocketllm-windows.zip containing the exe, both 4-bit models, the model licence, Start Chat.bat (starts the server and opens the page) and Run Benchmark.bat (saves results to benchmark.txt); and an MIT license for Hemang Dulange, crediting SmolLM2 and its Apache 2.0 licence.
   Done when a fresh clone into a temporary folder builds and passes everything by following only the README, and all memory limits still pass. Send me the Windows exe and the final bundle.

Now do Phase 1.