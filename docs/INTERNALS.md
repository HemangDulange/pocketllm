# How PocketLLM works, step by step

This page follows one question from the keyboard to the first word of the answer. Every step names the file where it
happens. The example is the 360M model and the question "What is the capital of France?".

## 1. Text becomes tokens

A model does not see letters. It sees numbers from a fixed list of 49,152 **tokens**, which are words or pieces of words.
`src/tokenizer.cpp` turns text into them:

1. The text is cut into pieces: words (with the space in front), punctuation, spaces, and every digit on its own.
2. Each piece starts as single bytes.
3. The pair of neighbours that ranks best in a list of 48,900 merge rules is joined, again and again, until no rule fits.
   This method is called byte pair encoding.

`The capital of France is 2024!` becomes 11 tokens: `The` (504), ` capital` (3575), ` of` (282), ` France` (4649),
` is` (314), a space (216), then `2`, `0`, `2`, `4` and `!`. Try it: `pocketllm inspect --text "your text" MODEL.pllm`.

The rules must be followed exactly. One wrong token, and the model reads something else. So the tests compare 301,948
tokens of Wikipedia text and 12,005 random strings with the original tokenizer.

## 2. A chat becomes one text

The model was trained on chats in a certain format, so `encode_chat` in `src/tokenizer.cpp` writes the conversation that
way:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

The model will simply continue this text. That is all it ever does: given some tokens, say which token probably comes next.

## 3. Tokens become vectors

The **embedding** is a table with one row of 960 numbers for each token. The engine (`src/engine.cpp`) looks up the row of
every token. From here on, a token is a list of 960 numbers, its **state**. All later steps add something to this state.

## 4. Thirty-two layers of the same two steps

Each of the 32 layers first lets tokens exchange information (attention) and then lets each token think for itself
(feed-forward). Before each step, the state is scaled to a standard size (RMSNorm), and the result is added to the state.

### Attention: looking at other words

For every token, three small vectors are computed by multiplying the state with three matrices:

- a **query**: what am I looking for?
- a **key**: what do I have to offer?
- a **value**: what do I pass on?

The query of the current token is compared with the keys of all tokens up to now (a dot product). The results are turned
into weights that add up to 1 (softmax). Then the values are mixed in these proportions. In ` is`, for example, some
queries find the keys of `capital` and `France`, and their values flow into the state of ` is`.

This happens 15 times in parallel with different matrices; each one is a **head**. Three heads share one set of keys and
values ("grouped-query attention"), which makes the cache three times smaller.

**Position.** A dot product does not know the order of words. So queries and keys are rotated by an angle that grows with
their position (rotary position embedding, `rotate` in `src/kernels_impl.h`). The comparison then depends on how far apart
two words are.

### Feed-forward: thinking alone

The state is multiplied with two matrices into 2,560 numbers each. One result passes through a smooth switch (SiLU) and is
multiplied with the other, and a third matrix brings it back to 960 numbers (SwiGLU). About 60% of all work is done here (`benchmarks/profile.txt`).

## 5. The next word

After the last layer, the state of the last token is compared with all 49,152 rows of the embedding table. That gives one
score per token, the **logits**. Softmax turns them into probabilities. In our example, after "The capital of France is":

| Token | Probability |
|---|---|
| ` Paris` | 99.0% |
| ` the` | 0.3% |
| ` located` | 0.1% |

`src/sampler.cpp` then chooses: always the best one (greedy), or by chance in these proportions. Temperature makes the
choice bolder or more careful, top-k and top-p leave out unlikely tokens.

The chosen token is added to the text, and everything starts again for the next one, until the model writes `<|im_end|>`.

## 6. Not computing things twice

For the next word, keys and values of all earlier tokens are needed again, but they do not change. So they are kept in the
**cache**: 84 MB for 2,048 tokens, stored as 16-bit floats. Thanks to it, only the newest token goes through the layers.

The same cache helps between turns: `Generator::start` in `src/generator.cpp` finds out how much of the new prompt is the
same as before and computes only the rest.

When the context is full, `src/chat.cpp` drops the oldest questions and answers, but never the system text, and reads the
rest again.

## 7. Making the model small

The original weights have 16 bits each: 725 MB for the 360M model. Most of them are stored with 4 bits here, which means
only 16 different steps (`src/quant.h`). Each group of 32 weights has its own scale, so the steps fit the group.

Simply rounding every weight to the nearest step makes the 360M model 11.0% and the 135M model 15.7% worse (perplexity,
`benchmarks/calibration.txt`). The trick in `src/calibrate.cpp` is that errors can cancel: the output of a matrix is a sum,
so if one weight was rounded up, a later one can be rounded down to make up for it. To know which errors matter, the converter lets the model read 16,000 tokens of text and
records which inputs occur together. This idea is known as GPTQ. It brings the loss down to 3.3%
and 6.9% with the same file size. The most sensitive matrices (keys, values and the embedding) stay at 8 bits.

## 8. Making it fast

The main work is multiplying matrices with vectors. `src/kernels_impl.h` holds these inner loops.

- **Integers.** The vector is rounded to 8 bits for the moment of the product. Products of small integers are exact and
  fast: one AVX2 instruction does 32 of them.
- **Tiles.** Eight rows are stored interleaved, so that one 32-byte register holds 4 columns of 8 rows. The sums of 8 rows
  then grow side by side, and no slow sum across a register is needed.
- **Batches.** A prompt is read 32 tokens at a time. Each tile is loaded once and used for 4 tokens.
- **Threads.** `src/thread_pool.cpp` hands out parts of a matrix one by one. Between two parts only microseconds pass, so
  waiting threads stay awake for a moment before they go to sleep.

There is a version for plain C++, for AVX2 and for WebAssembly. All three run the same steps in the same order, so they
return exactly the same bits. The program asks the processor what it can do and picks one.

## 9. Guessing ahead

Checking five tokens at once takes much less time than computing five tokens one after the other. Speculative decoding
(`src/generator.cpp`) makes use of that. The small 135M model, or a similar place earlier in the text, guesses the next
tokens. The 360M model checks all of them in one go and keeps the guesses up to the first wrong one.

The output never changes, not even with random sampling: the random numbers depend only on the seed, the place in the text
and the token. So the main model makes the same choice with or without guesses.

Here the gain is small, because the helper is only 2.7 times smaller than the main model. The program measures both ways
and uses the faster one.

## 10. JSON that is always valid

With a schema, `src/json_schema.cpp` reads along byte by byte and knows at every point what may follow. All tokens that
would break the schema are ruled out before one is chosen. It also always knows the shortest valid ending. When only just
enough tokens are left for it, it writes this ending itself.

## 11. Never using too much memory

- The model file is **mapped**: the system reads pages from disk when they are first used, and they are never copied.
- Everything else lives in **one block** whose size is known before the start (`src/engine.cpp`, `src/memory.cpp`).
  While writing text, nothing is allocated; a test counts this.
- `--max-ram` is compared with this plan. If it does not fit, the context becomes shorter, and the program says so.
- Tests fill the whole context and compare the real peak with the limit.

## 12. The X-ray view

All numbers come from the same run that writes the text (`XRay` in `src/engine.h`):

- **Where it looked**: the attention weights of the last token, averaged over all heads.
- **How the guess formed**: after each layer, the engine runs the output step as if this were the last one. Early layers
  give strange answers, because the model is not done yet. In our example, layers 26 and 27 say ` City` and ` city`, and
  from layer 28 on the answer is ` Paris` (`benchmarks/xray-example.txt`).

These extra output steps make the X-ray slower than normal writing. The time shown per word leaves them out.

## 13. The browser version

`tools/build_wasm.sh` compiles the same files to WebAssembly. The page downloads the model in pieces of 10 MB, checks them,
keeps them in the browser's cache and copies each one straight into the engine's memory. The engine runs in a web worker,
so the page stays responsive, and it comes back after each token to see if someone clicked Stop. Its memory is limited to
256 MB by the module itself.
