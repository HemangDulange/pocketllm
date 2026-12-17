#!/usr/bin/env python3
"""Creates the committed tokenizer reference data from the Hugging Face tokenizer.

tests/data/wikitext2-test.txt       the wikitext-2-raw-v1 test split (CC BY-SA 3.0)
tests/data/wikitext2-test.ids       its token ids, u16 little-endian
tests/data/tokenizer-strings.bin    u32 count, then per string: u32 bytes, text, u32 ids, u16 ids...
tests/data/tokenizer-chats.bin      u32 count, then per chat: u32 generation prompt flag, u32 messages,
                                    (role, content as u32 bytes + text)..., u32 ids, u16 ids...
"""
import io, json, pathlib, random, struct, urllib.request
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

root = pathlib.Path(__file__).parent.parent
data = root / "tests" / "data"
model = root / "models" / "SmolLM2-135M-Instruct"
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
# Not AutoTokenizer: transformers 5 rebuilds a generic GPT-2 tokenizer there and loses SmolLM2's
# digit-splitting step. PreTrainedTokenizerFast uses the shipped tokenizer.json as it is.
config = json.loads((model / "tokenizer_config.json").read_text())
hf = PreTrainedTokenizerFast(tokenizer_file=str(model / "tokenizer.json"), chat_template=config["chat_template"])
u32 = lambda n: struct.pack("<I", n)
blob = lambda s: u32(len(s.encode())) + s.encode()
ids = lambda x: u32(len(x)) + struct.pack(f"<{len(x)}H", *x)

url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
table = pq.read_table(io.BytesIO(urllib.request.urlopen(url).read()))
text = "".join(table["text"].to_pylist())
(data / "wikitext2-test.txt").write_bytes(text.encode())
wiki = tok.encode(text).ids
assert wiki == hf(text)["input_ids"]
(data / "wikitext2-test.ids").write_bytes(struct.pack(f"<{len(wiki)}H", *wiki))

rng = random.Random(20260101)
planes = [(0x20, 0x7E), (0, 0xFF), (0x100, 0x24F), (0x300, 0x36F), (0x370, 0x5FF), (0x600, 0x8FF), (0x900, 0xDFF),
          (0x2000, 0x206F), (0x2070, 0x2BFF), (0x3000, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0xF900, 0xFFFF),
          (0x1F300, 0x1FAFF), (0x10000, 0x10FFFF), (0, 0x10FFFF)]
specials = [a.content for a in tok.get_added_tokens_decoder().values()]
snippets = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'", "'S", " ", "  ", "\n", "\n\n", "\t", "\r\n", "\u00a0", "\u2028", "\u3000",
            "0", "1", "42", "\u00b2", "\u0665", "\u216b", "\u2460", "the", " The", "ing", "don", "<", "<|", "|>", "<|im_", "e\u0301", "\u200d", "\ufeff"]
words = text[:200000].split(" ")
def char(lo_hi):
    while True:
        c = rng.randint(*lo_hi)
        if not 0xD800 <= c <= 0xDFFF: return chr(c)
def make(kind):
    n = rng.randint(1, 24)
    if kind == 0: r = rng.choice(planes); return "".join(char(r) for _ in range(n))
    if kind == 1: return "".join(char(rng.choice(planes)) for _ in range(n))
    if kind == 2: return "".join(rng.choice(snippets) for _ in range(n))
    if kind == 3: return "".join(rng.choice([rng.choice(snippets), char(rng.choice(planes)), rng.choice(words)]) for _ in range(n))
    if kind == 4: return "".join(rng.choice([rng.choice(specials), rng.choice(snippets), rng.choice(words)]) for _ in range(rng.randint(1, 8)))
    return " ".join(rng.sample(words, rng.randint(1, 10)))
strings = [""] + [make(i % 6) for i in range(12000)] + ["a" * 5000, " " * 3000, "ab" * 2000 + "\n" * 999, "\U0001F600" * 700]
out = [u32(len(strings))]
for s in strings:
    e = tok.encode(s).ids
    assert e == hf(s)["input_ids"], repr(s)
    out += [blob(s), ids(e)]
(data / "tokenizer-strings.bin").write_bytes(b"".join(out))

chats = [[("user", "Hello!")], [("system", "You are a pirate."), ("user", "Hi")],
         [("user", "  leading spaces\n\n"), ("assistant", "It's 42."), ("user", "\n\nWhy?  ")],
         [("system", ""), ("user", "")], [("user", "日本語 \U0001F600 1234")], [("assistant", "I start."), ("user", "ok")]]
for _ in range(60):
    c = [("system", " ".join(rng.sample(words, 5)))] if rng.random() < .5 else []
    for i in range(rng.randint(1, 7)): c.append((("user", "assistant")[i % 2], make(rng.choice([1, 2, 5])).replace("<|", "")))
    chats.append(c)
out = [u32(len(chats) * 2)]
for c in chats:
    for gen in (0, 1):
        e = hf.apply_chat_template([dict(role=r, content=t) for r, t in c], add_generation_prompt=bool(gen), tokenize=False)
        out += [u32(gen), u32(len(c))] + [blob(x) for m in c for x in m] + [ids(tok.encode(e).ids)]
(data / "tokenizer-chats.bin").write_bytes(b"".join(out))
print(len(wiki), "wikitext tokens,", len(strings), "strings,", len(chats) * 2, "chats")
