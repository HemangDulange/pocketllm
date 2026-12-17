# Progress

- [x] Phase 1: Loading and tokenizer
- [ ] Phase 2: Float model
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

## Notes for next session

- Reference data comes from `tools/make_tokenizer_reference.py`. Use the raw tokenizer.json as truth,
  not transformers' AutoTokenizer (see DECISIONS.md).
