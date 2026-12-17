#!/usr/bin/env python3
"""Creates data/calibration.txt, the text that the converter runs through a model to learn which
weights matter most: wikitext-2 TRAINING text (never the test split) and chats written by SmolLM2-360M."""
import io, pathlib, urllib.request
import pyarrow.parquet as pq, torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

root = pathlib.Path(__file__).parent.parent
url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet"
lines = pq.read_table(io.BytesIO(urllib.request.urlopen(url).read()))["text"].to_pylist()
tok = Tokenizer.from_file(str(root / "models/SmolLM2-360M-Instruct/tokenizer.json"))
model = AutoModelForCausalLM.from_pretrained(str(root / "models/SmolLM2-360M-Instruct"), dtype=torch.float32)
torch.manual_seed(1)
questions = ["How do volcanoes form?", "Write a short story about a lighthouse keeper.", "Write a C++ program that prints the first ten primes.",
    "What are the health benefits of walking?", "Explain how a bicycle stays upright.", "Give me five tips for learning a new language.",
    "Write a SQL query that counts orders per customer.", "Describe the water cycle as a numbered list.", "What is the difference between weather and climate?",
    "Write a JSON object that describes a book.", "How should I prepare for a job interview?", "Solve 3x + 5 = 20 step by step.",
    "Write a cover letter for a bakery job.", "What happened in the French Revolution?", "Compare cats and dogs as pets.", "Write a JavaScript function that sorts an array."]
chats = []
for q in questions:
    text = f"<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    ids = torch.tensor([tok.encode(text).ids])
    out = model.generate(ids, max_new_tokens=220, do_sample=True, temperature=0.7, top_p=0.9, eos_token_id=2, pad_token_id=2)
    chats.append(tok.decode(out[0].tolist(), skip_special_tokens=False) + "\n")
# Articles from all over the file, mixed with the chats so that every stretch holds both.
step = len(lines) // 48
articles = ["".join(lines[i * step:i * step + 12])[:1100] for i in range(48)]
text = ""
for i, c in enumerate(chats): text += "".join(articles[3 * i:3 * i + 3]) + "\n" + c
n = len(tok.encode(text).ids)
(root / "data").mkdir(exist_ok=True)
(root / "data/calibration.txt").write_text(text)
print(n, "tokens", len(text.encode()), "bytes")
