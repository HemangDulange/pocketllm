# 30 interview questions

Short answers with the files that prove them. Read `docs/INTERNALS.md` first.

## The model

**1. What happens between typing a question and the first word of the answer?**
The chat becomes one text with role markers, the text becomes tokens, each token becomes a vector, 32 layers of attention
and feed-forward change these vectors, and the last one is compared with every token in the vocabulary. The sampler picks
one. `src/chat.cpp`, `src/tokenizer.cpp`, `src/engine.cpp`, `src/sampler.cpp`

**2. Explain attention to someone who writes normal software.**
It is a soft lookup. Each token asks a question (query), all earlier tokens offer a label (key) and content (value). The
match between query and key decides how much of each content is mixed into the answer. `attend` in `src/kernels_impl.h`

**3. Why are scores divided by the square root of the head size?**
A dot product of 64 numbers grows with the number of terms. Without the division, softmax would give nearly all weight to
one token. `attend` in `src/kernels_impl.h`

**4. What is grouped-query attention, and why does it matter here?**
Several query heads share one key/value head: 15 and 5 in the 360M model. The cache is three times smaller, 84 MB instead of
252 MB for 2,048 tokens. `src/engine.cpp`, `allocate`

**5. How does the model know the order of words?**
Queries and keys are rotated by angles that grow with the position. Their dot product then depends on the distance between
two tokens. The angles are computed once at the start. `Engine::Engine` and `rotate`

**6. Why is there a causal mask in training, and where is it in your code?**
A token must not see the future. My code never computes future tokens for a query: for the token at position p, `attend`
only goes over positions 0 to p. `AttentionJob::positions` in `src/kernels.h`

**7. What does the key/value cache save, and what does it cost?**
Without it, every new word would need the whole text again. It costs memory that grows with the context, so it is stored in
half precision and part of the memory plan. `Engine::plan` in `src/engine.cpp`

## Correctness

**8. How do you know the engine is right?**
In steps. A simple float version is compared with transformers: logits within 0.00012 and 104 identical texts of 100
tokens. The fast engine is compared with the same reference. All kernels must agree with the plain C++ ones bit by bit.
`tests/test_float_model.cpp`, `tests/test_engine.cpp`, `tests/test_kernels.cpp`

**9. Why not expect exactly the same logits as PyTorch?**
Floating-point addition depends on the order. PyTorch adds in another order, so the last digits differ. The tolerance of
0.0005 is about 4 times the largest difference measured. `DECISIONS.md`, phase 2

**10. What was the hardest bug to find?**
Three good ones. First, `AutoTokenizer` in transformers 5 drops a rule of SmolLM2's tokenizer, so my reference was wrong, not my code.
Second, `push() + finish()` in one expression: C++ does not fix the order, and two compilers chose differently; only the exact
comparison between the browser and the native build showed it. Third, 8 bytes of valid UTF-8 have no token in SmolLM2 and
vanish silently. `DECISIONS.md`, phases 1 and 7

**11. How do you test a parser for files from the internet?**
Every length and offset is checked before use. Tests cut files at every position and change random bytes, and run under
AddressSanitizer. `src/safetensors.cpp`, `tests/test_safetensors.cpp`

## Making it small

**12. How does your 4-bit format work?**
Blocks of 32 weights share a scale. Each weight is one of 16 steps. With a 16-bit scale that makes 4.5 bits per weight.
`src/quant.h`

**13. Why do you need calibration data?**
Rounding errors add up in the output of a matrix. If you know which inputs occur together, a later weight can cancel the
error of an earlier one. It brought the loss in perplexity from 15.7% down to 6.9% for the 135M model, and from 11.0% to
3.3% for the 360M model, with the same file size. `src/calibrate.cpp`, `benchmarks/calibration.txt`

**14. Explain the mathematics of it in two sentences.**
The error of one output row is e H e', where e is the rounding error and H the sum of x x' over all inputs x. With a
Cholesky factor H = M'M it is a sum of squares that can be made small one column at a time. `src/calibrate.h`

**15. Why are some matrices at 8 bits?**
Keys and values are small but sensitive, and the embedding is also the output layer. They are 30% of the 360M file and protect
the quality. `type_of` in `src/model_file.cpp`

**16. How do you keep the converter below 300 MB when the model has 724 MB?**
It maps the source, works on a few rows at a time and tells the system to forget pages it is done with. Calibration goes
layer by layer. Measured peak: 172.7 MB. `convert_model`, `benchmarks/final-memory-limits.txt`

**17. How can you promise that memory never goes above a limit?**
All big parts are known before the start: file size, cache and working memory, computed by the same code that later hands
the memory out. A test fills the context completely and compares the real peak with plan and limit.
`Engine::plan`, `tests/test_memory.cpp`

**18. Do mapped pages count as memory use?**
I count them, because they are in RAM while the model runs. The system could take them back under pressure, so it is the
stricter number. `src/memory.cpp`

## Making it fast

**19. What did profiling tell you?**
For short prompts, 62% of the time goes into the feed-forward matrices. After 1,536 tokens, comparing queries with keys
takes 44% and is the largest part. So both the matrix and the attention loops were worth the work.
`benchmarks/profile.txt`, `benchmarks/speed-log.txt`

**20. Why store eight rows interleaved?**
A normal dot product ends with adding up one register, which is slow. With eight rows side by side, each lane of the register
belongs to one row and no such sum is needed. `q4_products` in `src/kernels_avx2.cpp`

**21. Why can you add 8 products in 16 bits without overflow?**
A 4-bit weight is stored as 0 to 15 and the vector lies between -127 and 127. Eight pairs give at most 8 x 2 x 15 x 127 = 30,480,
which is below 32,767. `src/kernels_avx2.cpp`

**22. Why no fused multiply-add, although the laptop has it?**
It rounds once instead of twice, so results would differ from WebAssembly and older processors. Most work is integer
arithmetic anyway. Identical bits make testing much stronger. `DECISIONS.md`, phase 3

**23. Why does writing scale worse than reading a prompt?**
Writing needs all weights from memory for each token, so memory speed is the limit. A prompt uses each loaded tile for many
tokens. `benchmarks/final-pocketllm.txt`

**24. How does your thread pool work?**
Threads take tasks from an atomic counter. Between jobs they spin for a moment and then sleep on a condition variable.
The counter balances the load when another program slows one thread down. `src/thread_pool.cpp`

**25. How do you compare with llama.cpp?**
On the test machine, llama.cpp with all instructions reads prompts 2.4 times and writes 1.7 times as fast with the 360M model.
Limited to AVX2, PocketLLM was faster with these two models and used 41% less memory than Q4_0. llama.cpp supports far
more models and hardware. `benchmarks/final-speed.txt`, `benchmarks/final-memory.txt`

## Decoding

**26. Why does speculative decoding not change the output?**
The main model checks every guess and only keeps those it would have chosen itself. For sampling, the random numbers
depend on seed, place and token only, so the choice is the same with or without a guess. `src/generator.cpp`, `src/sampler.cpp`

**27. When does it not help?**
When guesses are often wrong or the helper is not much smaller. Here it is 2.7 times smaller, and speed ranged from 0.78 to 1.32
times normal. So the program measures and falls back. `benchmarks/speculation.txt`

**28. How do you guarantee valid JSON?**
The schema becomes a state machine over bytes. Tokens that cannot lead to a valid result get no chance. When tokens run
out, it writes the shortest valid ending. 1,100 of 1,100 generations were valid. `src/json_schema.cpp`

## The app

**29. Is a local web server a security risk?**
Other web sites in the same browser could send requests to it. It listens on 127.0.0.1 only and refuses requests with a
foreign Host or Origin header. Text in a message can not fake a system message, because control markers are only added by
the program. `check_origin` in `src/server.cpp`, `encode_chat` in `src/tokenizer.cpp`

**30. What would you do next?**
Support more model families, use AVX-512 and ARM NEON kernels through the same interface, process several users at once,
and try a smaller draft model made by distillation. I would start with a wider set of kernels, because the interface and the
bit-exact tests already exist. `src/kernels.h`
