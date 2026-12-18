#!/usr/bin/env python3
"""Reference values for the X-ray view from transformers (float32, 135M model), for the last token of a few texts.

tests/data/xray-135M.bin: u32 texts, u32 layers; per text: u32 n, u16 ids[n]; per layer: f32 attention[n] (average
over all heads), u32 best token and f32 its probability if the model stopped after this layer."""
import pathlib, struct, torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
root = pathlib.Path(__file__).parent.parent
d = root / "models/SmolLM2-135M-Instruct"
tok = Tokenizer.from_file(str(d / "tokenizer.json"))
model = AutoModelForCausalLM.from_pretrained(str(d), dtype=torch.float32, attn_implementation="eager").eval()
texts = ["The capital of France is", "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
         "Mary gave the book to John because he wanted to read it. The person who received the book was"]
layers = model.config.num_hidden_layers
out = [struct.pack("<II", len(texts), layers)]
with torch.no_grad():
    for text in texts:
        ids = tok.encode(text).ids
        states = []
        hooks = [l.register_forward_hook(lambda m, i, o: states.append(o[0] if isinstance(o, tuple) else o)) for l in model.model.layers]
        r = model(torch.tensor([ids]), output_attentions=True)
        for h in hooks: h.remove()
        out.append(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}H", *ids))
        for i in range(layers):
            attention = r.attentions[i][0, :, -1, :].double().mean(0)
            state = states[i].reshape(len(ids), -1)[-1]
            p = torch.softmax(model.lm_head(model.model.norm(state)).double(), -1)
            best = int(p.argmax())
            out.append(struct.pack(f"<{len(ids)}f", *attention.tolist()) + struct.pack("<If", best, float(p[best])))
        print([tok.decode([int(torch.argmax(model.lm_head(model.model.norm(s.reshape(len(ids), -1)[-1]))))]) for s in states][-12:])
(root / "tests/data/xray-135M.bin").write_bytes(b"".join(out))
