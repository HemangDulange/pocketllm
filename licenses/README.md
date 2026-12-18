PocketLLM itself is under the MIT license (see `LICENSE`). It comes with or uses work by others:

- **SmolLM2-135M-Instruct and SmolLM2-360M-Instruct** by Hugging Face, Apache License 2.0 (`Apache-2.0.txt`).
  https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct
  The `.pllm` files in releases and in the browser demo are these models in another format. Changes: the
  weights were rounded to 4 and 8 bits. The models are not part of the source repository.
- **Atkinson Hyperlegible Next** by the Braille Institute, SIL Open Font License 1.1
  (`Atkinson-Hyperlegible-Next-OFL.txt`). Part of the web page.
- **React** by Meta, MIT license. Part of the web page.
- **WikiText-2** by Stephen Merity and others, CC BY-SA 3.0, made from Wikipedia. The test split in
  `tests/data/` and parts of the training split in `data/calibration.txt`.
  https://huggingface.co/datasets/Salesforce/wikitext
