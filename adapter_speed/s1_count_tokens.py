"""How many slotted usable tokens per batch does the S1 trainer see vs how many exist? (tokenizer + slotter only, no LLM forward)

  venv/bin/python -W ignore adapter_speed/s1_count_tokens.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import multitask_erase as mt  # noqa: E402
import s1_student as s1  # noqa: E402
import s1_stages as st  # noqa: E402
from multitask_prompts import anatomy  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from train_smollm3 import MODEL_PATH  # noqa: E402


def main():
    blob, targets, _, _ = s1.load_targets()
    layout = mt.load_layout(blob)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    tok.padding_side = "left"
    rows = st.load_train_rows()
    spans = anatomy(tok, rows)
    batches = st.make_batches(spans)[:300]
    slotter = mt.RegionSlotter(layout, strict=False)
    per_batch = {l: [] for l in (0, 17, 35)}
    prompt_tokens, slotted = [], []
    for ids in batches:
        batch, batch_spans = [rows[i] for i in ids], [spans[i] for i in ids]
        enc = st.encode(tok, batch, "cpu")
        mask = enc["attention_mask"].bool()
        slotter.set_batch(batch, batch_spans, mask.device)
        slots = slotter(mask)
        prompt_tokens.append(int(mask.sum()))
        active = mask & (slots != layout.null)
        slotted.append(int(active.sum()))
        for layer in per_batch:
            use = targets[layer]["usable"]
            per_batch[layer].append(int((active & use[slots.clamp(max=len(use) - 1)]).sum()))
    print("batches measured:", len(batches), "(6 prompts each)")
    print("tokens per batch: all %.0f | slotted %.0f" % (np.mean(prompt_tokens), np.mean(slotted)))
    for layer, counts in per_batch.items():
        counts = np.array(counts)
        print(f"layer {layer}: usable slotted tokens per batch mean {counts.mean():.0f} (min {counts.min()}, max {counts.max()}); "
              f"share of batches over the {st.MAX_TOKENS} cap {np.mean(counts > st.MAX_TOKENS):.0%}; "
              f"fraction of tokens kept by the cap {np.minimum(counts, st.MAX_TOKENS).sum() / counts.sum():.0%}")


if __name__ == "__main__":
    main()
