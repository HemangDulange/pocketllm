#!/usr/bin/env python3
"""Runs the original models in transformers (float32) and stores what our engine must reproduce.

tests/data/logits-135M.bin, logits-360M.bin:
  u32 prompts, u32 new tokens, u32 logit positions per prompt, u32 sampled ids, u32 ids[sampled]
  per prompt: u32 n, u16 prompt ids[n], u16 greedy ids[new tokens]
    per position: u32 tokens fed before these logits, f32 sampled logits[...], u32 top ids[10], f32 top logits[10],
                  f64 log-sum-exp of all logits, f64 L2 norm of all logits
tests/data/sampling.bin: distributions after temperature, top-k and top-p, from transformers' own classes
"""
import json, pathlib, random, struct, sys
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

root = pathlib.Path(__file__).parent.parent
data = root / "tests" / "data"
NEW, SAMPLED = 100, 192
tok = Tokenizer.from_file(str(root / "models/SmolLM2-135M-Instruct/tokenizer.json"))
wiki = (data / "wikitext2-test.txt").read_text().splitlines()
system = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
chat = lambda u, s=system: f"<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"

questions = ["What is the capital of France?", "Explain gravity to a five year old.", "Write a haiku about the sea.",
    "List three uses for a paperclip.", "What is 17 + 25?", "Translate 'good morning' into Spanish.", "Who wrote Hamlet?",
    "Give me a recipe for pancakes.", "Why is the sky blue?", "Write a Python function that reverses a string.",
    "What are the primary colours?", "Summarise the plot of Romeo and Juliet in two sentences.", "How do I tie a tie?",
    "Name five animals that live in Africa.", "What is photosynthesis?", "Write a polite email asking for a day off.",
    "Is a tomato a fruit or a vegetable?", "Tell me a joke about computers.", "What should I pack for a camping trip?",
    "How many days are there in a leap year?"]
prompts = [chat(q) for q in questions]
prompts += [chat("Hi!", "You are a pirate. Answer like one."), chat("What is in this list: 1, 2, 3?", "Answer with JSON only."),
            chat("日本の首都はどこですか?"), chat("Qu'est-ce qu'un ordinateur ?")]
prompts += ["Once upon a time", "The quick brown fox", "def fibonacci(n):\n", "#include <iostream>\n\nint main() {\n", "1 2 3 4 5 6 7",
            "SELECT name FROM users WHERE", "Dear Sir or Madam,\n\n", "The three laws of motion are", "a", " ", "\n\n\n", "<|endoftext|>",
            "{\"name\": \"Alice\", \"age\":", "Question: What is 2+2?\nAnswer:", "\U0001F600\U0001F680", "x" * 60]
long_lines = [l for l in wiki if len(l) > 500]
prompts += [long_lines[i][:400 + 60 * i] for i in range(8)]
prompts += ["\n".join(long_lines[10:13])[:4000], "\n".join(long_lines[20:24])[:6000], chat("Summarise this text: " + long_lines[30][:2500]),
            chat("Repeat after me: " + "red green blue " * 40)]
assert len(prompts) >= 50

rng = random.Random(7)
sampled = sorted(rng.sample(range(49152), SAMPLED))

def run(size):
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(str(root / f"models/SmolLM2-{size}-Instruct"), dtype=torch.float32)
    model.eval()
    where = [0, NEW // 3, NEW - 1]
    out = [struct.pack("<IIII", len(prompts), NEW, len(where), SAMPLED), struct.pack(f"<{SAMPLED}I", *sampled)]
    margin = 1e9
    with torch.no_grad():
        for p, text in enumerate(prompts):
            ids = tok.encode(text).ids
            greedy, records, cache, feed, fed = [], [], None, torch.tensor([ids]), 0
            for step in range(NEW):
                r = model(feed, past_key_values=cache, use_cache=True, logits_to_keep=1)
                fed += feed.shape[1]
                cache, logits = r.past_key_values, r.logits[0, -1].double()
                top = torch.topk(logits, 10)
                margin = min(margin, float(top.values[0] - top.values[1]))
                if step in where:
                    records.append(struct.pack("<I", fed) + struct.pack(f"<{SAMPLED}f", *logits[sampled].tolist())
                        + struct.pack("<10I", *top.indices.tolist()) + struct.pack("<10f", *top.values.tolist())
                        + struct.pack("<dd", float(torch.logsumexp(logits, 0)), float(logits.norm())))
                greedy.append(int(top.indices[0]))
                feed = torch.tensor([[greedy[-1]]])
            out += [struct.pack("<I", len(ids)), struct.pack(f"<{len(ids)}H", *ids), struct.pack(f"<{NEW}H", *greedy)] + records
            if p in (0, 9, 24): print(repr(tok.decode(greedy)[:150]))
    (data / f"logits-{size}.bin").write_bytes(b"".join(out))
    print(size, len(prompts), "prompts, smallest gap between the best two logits:", margin)

def sampling():
    g = torch.Generator().manual_seed(3)
    cases = [(1.0, 0, 1.0), (0.7, 0, 1.0), (1.0, 5, 1.0), (1.0, 0, 0.9), (0.5, 10, 0.8), (2.0, 40, 0.95), (1.3, 1, 1.0), (1.0, 0, 0.01), (0.2, 3, 0.5)]
    out = [struct.pack("<I", len(cases) * 4)]
    for temperature, k, p in cases:
        for _ in range(4):
            logits = torch.randn(1, 64, generator=g) * 3
            x = TemperatureLogitsWarper(temperature)(None, logits) if temperature != 1.0 else logits
            if k: x = TopKLogitsWarper(k)(None, x)
            if p < 1: x = TopPLogitsWarper(p)(None, x)
            out.append(struct.pack("<fIf", temperature, k, p) + struct.pack("<64f", *logits[0].tolist()) + struct.pack("<64f", *torch.softmax(x[0], 0).tolist()))
    (data / "sampling.bin").write_bytes(b"".join(out))

sampling()
for size in sys.argv[1:] or ["135M", "360M"]: run(size)
