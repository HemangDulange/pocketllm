# Progress

- [x] Phase 1: Loading and tokenizer
- [x] Phase 2: Float model
- [ ] Phase 3: Compression and memory
- [ ] Phase 4: Speed
- [ ] Phase 5: Smart decoding
- [ ] Phase 6: App
- [ ] Phase 7: Browser demo
- [ ] Phase 8: Finish

## How to check everything

    tools/download_models.sh      # 1 GB, once
    tools/check_all.sh            # g++, clang, ASan+UBSan, TSan
    tools/build_windows.sh        # cross-build, needs: pip install ziglang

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

## Notes for next session

- Reference data comes from `tools/make_tokenizer_reference.py`. Use the raw tokenizer.json as truth,
  not transformers' AutoTokenizer (see DECISIONS.md).
- `test_float_model` takes about 20 minutes in release mode; run it when float_model, sampler or the loader change.
