"""Step 3 of TASKS.md (part 2): concept-flow USE maps. Where does erasing the concept actually change the answer?

For an example sentence, with the position-specific erasers (one per template position, one for sentence tokens):
  cell   (task 3.6): erase at ONE layer and ONE token; record  delta = raw score - edited score
  row    (task 3.7): erase at one layer, all sentence-dependent tokens
  column (task 3.7): erase at one token, all of the layers we have erasers for
The score is the model's "Hum" minus "Not" at the first answer token (one forward pass, no generation).
Positive delta = erasing there pushes the answer toward "Not humorous" (the concept was being used).
Layers are the 7 where erasers exist (35, 30, 25, 20, 15, 10, 5); the read map (flow_map.py) covers all 36.

  venv/bin/python -u adapter_speed/flow_use.py --erasers v1|v2 [--smoke]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32  # noqa: E402
from erase_sweep import SWEEP_DIR, load_model  # noqa: E402
from flow_map import EXAMPLES, FIGURES, READ_OUT, column_kinds  # noqa: E402
from switch_test import answer_token_ids  # noqa: E402
from train_smollm3 import DEVICE, format_prompt, seed_all  # noqa: E402

USE_LAYERS = [35, 30, 25, 20, 15, 10, 5]
CHUNK = 32
USE_OUT = SWEEP_DIR / "flow_use.pt"


class CellEditor:
    """Applies the position-specific eraser to chosen (row, column) cells of chosen layers, via forward hooks."""

    def __init__(self, maps):
        self.S, self.prefix_len = maps["suffix_len"], maps["prefix_len"]
        self.mats = {l: {name: tuple(torch.as_tensor(t).to(DEVICE, FP32) for t in parts["real"])
                         for name, parts in maps["layers"][l].items()} for l in USE_LAYERS}

    def kind_name(self, kind):
        return "body" if kind == self.S else f"suffix_{kind + 1}"

    def install(self, model, plan, T):
        kinds, handles = column_kinds(T, self.S), []
        for layer, edits in plan.items():
            def hook(module, args, output, layer=layer, edits=edits):
                hs = output[0] if isinstance(output, tuple) else output
                for row, cols in edits:
                    for col in cols:
                        A, b = self.mats[layer][self.kind_name(kinds[col])]
                        hs[row, col] = F.linear(hs[row, col][None], A, b)[0]
            handles.append(model.model.layers[layer].register_forward_hook(hook))
        return handles


def scores(model, tok, prompt, rows, editor=None, plan=None):
    ids = answer_token_ids(tok)
    enc = tok([prompt] * rows, return_tensors="pt").to(DEVICE)
    handles = editor.install(model, plan, enc["input_ids"].shape[1]) if plan else []
    with torch.inference_mode():
        logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    for h in handles:
        h.remove()
    return (logits[:, ids[0]] - logits[:, ids[1]]).cpu().numpy()


def use_map(model, tok, editor, sentence):
    prompt = format_prompt(tok, sentence)
    T = len(tok(prompt)["input_ids"])
    cols = list(range(editor.prefix_len, T))
    base = float(scores(model, tok, prompt, 1)[0])
    jobs = ([("cell", li, c) for li in range(len(USE_LAYERS)) for c in cols] + [("row", li, None) for li in range(len(USE_LAYERS))]
            + [("column", None, c) for c in cols])
    delta = np.zeros(len(jobs))
    for start in range(0, len(jobs), CHUNK):
        chunk = jobs[start:start + CHUNK]
        plan = {l: [] for l in USE_LAYERS}
        for r, (kind, li, c) in enumerate(chunk):
            if kind == "cell":
                plan[USE_LAYERS[li]].append((r, [c]))
            elif kind == "row":
                plan[USE_LAYERS[li]].append((r, cols))
            else:
                for l in USE_LAYERS:
                    plan[l].append((r, [c]))
        delta[start:start + len(chunk)] = base - scores(model, tok, prompt, len(chunk), editor, plan)
    n_cell = len(USE_LAYERS) * len(cols)
    return {"base_score": base, "cell": delta[:n_cell].reshape(len(USE_LAYERS), len(cols)),
            "row": delta[n_cell:n_cell + len(USE_LAYERS)], "column": delta[n_cell + len(USE_LAYERS):]}


def plot(examples, use_maps, read_maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#dddddd")
    for i, (ex, um, rm) in enumerate(zip(examples, use_maps, read_maps)):
        fig, axes = plt.subplots(2, 2, figsize=(16, 9), gridspec_kw={"height_ratios": [3, 1.6], "width_ratios": [20, 1.4]})
        tokens = [repr(t)[1:-1] for t in rm["tokens"]]
        ax = axes[0, 0]
        im = ax.imshow(np.ma.masked_invalid(rm["score"]), aspect="auto", origin="lower", cmap=cmap, vmin=-0.5, vmax=1.5)
        ax.set_ylabel("layer (read map: how funny-like)")
        ax.set_xticks([])
        ax.set_title(f"{ex['group']} (label {ex['label']}, raw score {um['base_score']:+.1f}): {ex['sentence'][:90]}", fontsize=9)
        fig.colorbar(im, cax=axes[0, 1])
        lim = max(1.0, float(np.abs(um["cell"]).max()))
        ax = axes[1, 0]
        im2 = ax.imshow(um["cell"][::-1], aspect="auto", origin="lower", cmap="PuOr_r", vmin=-lim, vmax=lim)  # layer 35 on top, like the read map
        ax.set_yticks(range(len(USE_LAYERS)))
        ax.set_yticklabels(USE_LAYERS[::-1])
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=6)
        ax.set_ylabel("layer (use map: change in answer)")
        fig.colorbar(im2, cax=axes[1, 1])
        fig.savefig(FIGURES / f"flow_example_{i:02d}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--erasers", choices=["v1", "v2"], default="v2")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seed_all()
    path = SWEEP_DIR / ("clean_erasers_v2.pt" if args.erasers == "v2" else "clean_erasers.pt")
    editor = CellEditor(torch.load(path, weights_only=False))
    read = torch.load(READ_OUT, weights_only=False)
    examples = read["examples"][:2] if args.smoke else read["examples"]
    model, tok = load_model("right", FP32)  # rows are identical prompts, so no padding is needed
    use_maps = []
    for ex in examples:
        use_maps.append(use_map(model, tok, editor, ex["sentence"]))
        print(f"{ex['group']}: base {use_maps[-1]['base_score']:+.2f}, row effects {np.round(use_maps[-1]['row'], 2)}", flush=True)
    torch.save({"examples": examples, "use_maps": use_maps}, USE_OUT)
    plot(examples, use_maps, read["example_maps"][:len(examples)])
    print("saved", USE_OUT)


if __name__ == "__main__":
    main()
