"""Step 6.4-6.6: layer x token-slot maps with a separately fitted `sentence_end` eraser in EVERY cell.

Cell = (layer 0..35, slot 0..115). Slot = prefix token (left index 0..70), or the offset from the end shifted by 71
(slot 71 = the readout token, 72..82 = the rest of the template, 83.. = sentence tokens counted from the sentence end).
Prompts longer than 116 tokens are excluded (4.7% of test), exactly as in layer_token_eraser.py.

  fit : one rank-one class-mean eraser per cell, all 36 layers, train split.
  read: held-out AUC of each cell's own direction on the test split (is the concept linearly readable there?).
  use : on a length-stratified prompt sample, erase ONE cell and record raw - edited readout (Humorous - Not
        logit at the last token); also one layer for all slots (row) and one slot at all layers (column),
        each with a random-direction control. Single unpadded prompt per batch row: no padding effects.
  plot: heatmaps of read and use maps with the support strip.

  venv/bin/python -u adapter_speed/flow_cells.py --stage fit|read|use|plot|all  [--n-prompts 40] [--smoke]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32, prompt_edges  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from layer_token_eraser import Slotter, fit_maps, select_splits  # noqa: E402
from switch_test import answer_token_ids  # noqa: E402
from train_smollm3 import format_prompt, load_data_rows, seed_all  # noqa: E402

N_LAYERS, KEYING, BATCH, CHUNK = 36, "sentence_end", 16, 48
MIN_TEST_PER_CLASS = 10
MIN_USE_PROMPTS = 5  # use-map cells need at least this many sampled prompts of the class
MAPS = HERE / "artifacts" / "per_cell_maps_sentence_end.pt"
READ_OUT = HERE / "results" / "flow_cells_read.npz"
USE_OUT = HERE / "results" / "flow_cells_use.npz"
FIGURES = HERE / "results" / "figures"


def setup(tok, rows):
    selected, exclusions, max_position, support = select_splits(tok, rows)
    prefix_len, suffix_len = prompt_edges(tok, rows["train"]["sentence"].tolist())
    return selected, Slotter(KEYING, max_position + 1, prefix_len, suffix_len), exclusions, support


# --------------------------------------------------------------------- fit
def fit(model, tok, selected, slotter):
    maps = fit_maps(model, tok, selected, slotter, layers=list(range(N_LAYERS)))
    torch.save(maps, MAPS)
    print("saved", MAPS, flush=True)


# -------------------------------------------------------------------- read
def read(model, tok, selected, slotter):
    maps = torch.load(MAPS, weights_only=False)["maps"]["real"]
    test, n_slots, dev = selected["test"], slotter.n_slots, model.device
    labels = test["labels"]
    scores = np.full((N_LAYERS, len(labels), n_slots), np.nan, dtype=np.float32)
    cent = {l: torch.as_tensor(maps[l]["center"], device=dev) for l in range(N_LAYERS)}
    unit = {l: torch.as_tensor(maps[l]["direction"], device=dev) for l in range(N_LAYERS)}
    captured, handles = {}, []
    for l in range(N_LAYERS):
        def hook(module, args, output, l=l):
            captured[l] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[l].register_forward_hook(hook))
    try:
        prompts = [format_prompt(tok, s) for s in test["sentences"]]
        for start in range(0, len(prompts), BATCH):
            enc = tok(prompts[start:start + BATCH], return_tensors="pt", padding=True).to(dev)
            mask = enc["attention_mask"].bool()
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            slot = slotter(mask)
            rows, cols = mask.nonzero(as_tuple=True)
            slot_rc = slot[rows, cols]
            for l in range(N_LAYERS):
                h = captured[l][rows, cols].float()
                proj = ((h - cent[l][slot_rc]) * unit[l][slot_rc]).sum(-1)
                scores[l, rows.cpu().numpy() + start, slot_rc.cpu().numpy()] = proj.cpu().numpy()
            print(f"read {start}/{len(prompts)}", flush=True)
    finally:
        for h in handles:
            h.remove()
    auc = np.full((N_LAYERS, n_slots), np.nan)
    count = np.zeros((n_slots, 2), dtype=int)
    for s in range(n_slots):
        present = np.isfinite(scores[0, :, s])
        count[s] = [int((present & (labels == 0)).sum()), int((present & (labels == 1)).sum())]
        if count[s].min() < MIN_TEST_PER_CLASS:
            continue
        for l in range(N_LAYERS):
            auc[l, s] = roc_auc_score(labels[present], scores[l, present, s])
    np.savez(READ_OUT, auc=auc, test_count=count)
    print("saved", READ_OUT, flush=True)


# --------------------------------------------------------------------- use
class CellPlan:
    """Edits chosen (batch row, token position) cells at chosen layers of ONE unpadded prompt, via hooks."""

    def __init__(self, maps, slot_t, device):
        self.t = {kind: {l: tuple(torch.as_tensor(maps[kind][l][k], device=device)[slot_t.cpu().numpy()]
                                  for k in ("center", "direction", "strength")) for l in range(N_LAYERS)}
                  for kind in maps}

    def install(self, model, kind, plan):
        handles = []
        for layer, mask in plan.items():
            center, unit, strength = self.t[kind][layer]

            def hook(module, args, output, center=center, unit=unit, strength=strength, mask=mask):
                hid = output[0] if isinstance(output, tuple) else output
                if hid.shape[1] == 1:
                    return None
                v = hid.float()
                coef = ((v - center) * unit).sum(-1, keepdim=True) * strength[None, :, None]
                hid = torch.where(mask[..., None], v - coef * unit, v).to(hid.dtype)
                return (hid,) + tuple(output[1:]) if isinstance(output, tuple) else hid
            handles.append(model.model.layers[layer].register_forward_hook(hook))
        return handles


def raw_layer_states(model, ids):
    """Output of every decoder layer for one unedited prompt, [layers][1, T, D]."""
    states, handles = {}, []
    for l in range(N_LAYERS):
        handles.append(model.model.layers[l].register_forward_hook(
            lambda m, a, o, l=l: states.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach())))
    try:
        with torch.inference_mode():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return states


@torch.inference_mode()
def logits_from_layer(model, hidden, start_layer):
    """Run layers start_layer+1.. on `hidden` (the edited output of start_layer): skips the unchanged lower layers."""
    B, T, _ = hidden.shape
    position_ids = torch.arange(T, device=hidden.device)[None].expand(B, -1)
    position_embeddings = model.model.rotary_emb(hidden, position_ids)
    causal = torch.zeros(T, T, device=hidden.device, dtype=hidden.dtype)
    causal.masked_fill_(torch.ones(T, T, dtype=torch.bool, device=hidden.device).triu(1), torch.finfo(hidden.dtype).min)
    for layer in model.model.layers[start_layer + 1:N_LAYERS]:
        out = layer(hidden, attention_mask=causal[None, None], position_ids=position_ids,
                    position_embeddings=position_embeddings)
        hidden = out[0] if isinstance(out, tuple) else out
    return model.lm_head(model.model.norm(hidden[:, -1])).float()


@torch.inference_mode()
def cell_effects(model, planner, raw_states, layer, positions, kind, hum, nott):
    """Readout after erasing only (layer, position) for each position in the chunk (fast path)."""
    center, unit, strength = planner.t[kind][layer]
    hidden = raw_states[layer].expand(len(positions), -1, -1).clone()
    rows = torch.arange(len(positions), device=hidden.device)
    v = hidden[rows, positions]
    coef = ((v - center[positions]) * unit[positions]).sum(-1, keepdim=True) * strength[positions][:, None]
    hidden[rows, positions] = v - coef * unit[positions]
    logits = logits_from_layer(model, hidden, layer)
    return (logits[:, hum] - logits[:, nott]).cpu().numpy()


def sample_prompts(test, n_per_class):
    """Evenly spaced length quantiles within each class, so the long-prompt slots get covered."""
    chosen = []
    for label in (0, 1):
        idx = np.flatnonzero(test["labels"] == label)
        idx = idx[np.argsort(test["lengths"][idx], kind="stable")]
        chosen += idx[np.linspace(0, len(idx) - 1, n_per_class).round().astype(int)].tolist()
    return chosen


def use(model, tok, selected, slotter, n_prompts):
    maps = torch.load(MAPS, weights_only=False)["maps"]
    dev, n_slots = model.device, slotter.n_slots
    hum, nott = answer_token_ids(tok)
    test = selected["test"]
    pick = sample_prompts(test, n_prompts // 2)
    cell = np.full((len(pick), N_LAYERS, n_slots), np.nan, dtype=np.float32)
    row = {k: np.full((len(pick), N_LAYERS), np.nan, dtype=np.float32) for k in ("real", "control")}
    col = {k: np.full((len(pick), n_slots), np.nan, dtype=np.float32) for k in ("real", "control")}

    def score(planner, ids, kind=None, plan=None):
        handles = planner.install(model, kind, plan) if plan else []
        try:
            with torch.inference_mode():
                logits = model(input_ids=ids, position_ids=torch.arange(ids.shape[1], device=dev)[None].expand(len(ids), -1),
                               use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally:
            for h in handles:
                h.remove()
        return (logits[:, hum] - logits[:, nott]).cpu().numpy()

    for n, i in enumerate(pick):
        ids = tok(format_prompt(tok, test["sentences"][i]), return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        T = ids.shape[1]
        slot_t = slotter(torch.ones(1, T, dtype=torch.bool))[0]
        planner = CellPlan(maps, slot_t, dev)
        raw = score(planner, ids)[0]
        slots = slot_t.cpu().numpy()
        raw_states = raw_layer_states(model, ids)
        for layer in range(N_LAYERS):  # single cells, fast path
            for c0 in range(0, T, CHUNK):
                pos = torch.arange(c0, min(c0 + CHUNK, T), device=dev)
                cell[n, layer, slots[pos.cpu().numpy()]] = raw - cell_effects(model, planner, raw_states, layer, pos,
                                                                              "real", hum, nott)
        for kind in ("real", "control"):  # row: one layer, all slots; column: one slot, all layers
            eye = torch.eye(N_LAYERS, dtype=torch.bool, device=dev)
            plan = {l: eye[l][:, None].expand(N_LAYERS, T) for l in range(N_LAYERS)}
            row[kind][n] = raw - score(planner, ids.expand(N_LAYERS, -1), kind, plan)
            by_pos = torch.eye(T, dtype=torch.bool, device=dev)
            col_scores = np.concatenate([score(planner, ids.expand(len(by_pos[c0:c0 + CHUNK]), -1), kind,
                                               {l: by_pos[c0:c0 + CHUNK] for l in range(N_LAYERS)})
                                         for c0 in range(0, T, CHUNK)])
            col[kind][n, slots] = raw - col_scores
        print(f"use prompt {n + 1}/{len(pick)} (len {T}, label {test['labels'][i]})", flush=True)
        np.savez(USE_OUT, cell=cell, row_real=row["real"], row_control=row["control"], col_real=col["real"],
                 col_control=col["control"], labels=test["labels"][pick], lengths=test["lengths"][pick])
    print("saved", USE_OUT, flush=True)


# -------------------------------------------------------------------- plot
def display_order(slotter):
    """Reading order: prefix, then sentence start ... sentence end, template, readout token last."""
    return list(range(slotter.prefix_len)) + list(range(slotter.n_slots - 1, slotter.prefix_len - 1, -1))


def token_ticks(slotter, n_rest):
    """Tick positions/labels for the sentence+template axis: offset from the end of the prompt (0 = readout token)."""
    last = n_rest - 1
    offsets = [0, 5, 10, 15, 20, 25, 30, 35, 40, last]
    return [last - o for o in offsets], ["readout" if o == 0 else f"-{o}" for o in offsets]


def plot(slotter):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.gridspec import GridSpec
    FIGURES.mkdir(parents=True, exist_ok=True)
    order = display_order(slotter)
    P = slotter.prefix_len
    read, use_ = np.load(READ_OUT), np.load(USE_OUT)
    labels = use_["labels"]
    means = {}
    for c in (1, 0):  # mask cells that rest on fewer than MIN_USE_PROMPTS prompts of this class
        cells = use_["cell"][labels == c]
        mean = np.nanmean(cells, axis=0)
        mean[np.isfinite(cells).sum(0) < MIN_USE_PROMPTS] = np.nan
        means[c] = mean[:, order]
    bound = max(np.nanmax(np.abs(m)) for m in means.values())
    panels = [("Read map: held-out AUC of the cell's own direction (blank = under 10 test prompts per class)",
               read["auc"][:, order], dict(cmap="viridis", vmin=0.5, vmax=1.0), None),
              ("Use map, funny prompts (n=20, blank = under 5 prompts): raw - edited readout; positive = erasing pushes toward 'Not'",
               means[1], dict(cmap="RdBu_r", norm=SymLogNorm(linthresh=0.1, vmin=-bound, vmax=bound)), bound),
              ("Use map, plain prompts (n=20, blank = under 5 prompts): raw - edited readout; negative = erasing pushes toward 'Humorous'",
               means[0], dict(cmap="RdBu_r", norm=SymLogNorm(linthresh=0.1, vmin=-bound, vmax=bound)), bound)]
    fig = plt.figure(figsize=(17, 15))
    gs = GridSpec(4, 3, figure=fig, width_ratios=[1.0, 2.6, 0.05], height_ratios=[0.8, 4, 4, 4], wspace=0.02, hspace=0.32)
    rest_ticks, rest_labels = token_ticks(slotter, len(order) - P)
    boundary = len(order) - P - slotter.suffix_len - 0.5  # between sentence and template, in the right-hand axes
    support = read["test_count"].min(1)[order]
    for part, sl in enumerate((slice(0, P), slice(P, None))):
        ax = fig.add_subplot(gs[0, part])
        ax.fill_between(range(len(support[sl])), support[sl], step="mid", color="gray")
        ax.axhline(MIN_TEST_PER_CLASS, color="r", lw=0.8)
        ax.set_xticks([])
        ax.set_ylim(0, 500)
        ax.set_xlim(-0.5, len(support[sl]) - 0.5)
        if part == 0:
            ax.set_ylabel("test prompts per\nclass with slot\n(red = mask level)")
        else:
            ax.set_yticks([])
            ax.set_title("sentence (counted from its end) | template", fontsize=9)
    for row, (title, data, kwargs, _) in enumerate(panels, start=1):
        for part, sl in enumerate((slice(0, P), slice(P, None))):
            ax = fig.add_subplot(gs[row, part])
            im = ax.imshow(data[:, sl], aspect="auto", origin="lower", **kwargs)
            if part == 0:
                ax.set_ylabel("layer")
                ax.set_xticks([0, 20, 40, 60, 70])
                ax.set_title(title, loc="left", fontsize=10)
                ax.set_xlabel("prefix token index" if row == 3 else "")
                ax.set_xticklabels([0, 20, 40, 60, 70] if row == 3 else [])
            else:
                ax.axvline(boundary, color="k", lw=0.8, ls="--")
                ax.set_yticks([])
                ax.set_xticks(rest_ticks)
                ax.set_xticklabels(rest_labels if row == 3 else [])
                ax.set_xlabel("tokens from the end of the prompt (template = last 12, 0 = readout)" if row == 3 else "")
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[row, 2]))
        if row > 1:
            ticks = [t for t in (-3, -1, -0.3, -0.1, 0, 0.1, 0.3, 1, 3) if abs(t) <= bound]
            cb.set_ticks(ticks)
            cb.set_ticklabels([str(t) for t in ticks])
    fig.text(0.01, 0.995, "Prefix tokens are identical in every prompt, so AUC above 0.5 there is probably numerical noise (unverified: sharp step near token 46).",
             fontsize=9, va="top")
    fig.savefig(FIGURES / "flow_cells_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, (ax_row, ax_col) = plt.subplots(2, 1, figsize=(15, 8))
    for cls, style in ((1, "-"), (0, ":")):
        name = "funny" if cls else "plain"
        sel = labels == cls
        ax_row.plot(np.nanmean(use_["row_real"][sel], axis=0), color="C3", ls=style, label=f"whole layer, {name}")
        ax_row.plot(np.nanmean(use_["row_control"][sel], axis=0), color="C0", ls=style, label=f"whole layer, random direction, {name}")
        ax_row.plot(np.nanmean(use_["cell"][sel][:, :, slotter.prefix_len], axis=0), color="C2", ls=style,
                    label=f"readout token only, {name}")
        ax_col.plot(np.nanmean(use_["col_real"][sel], axis=0)[order], color="C3", ls=style, label=f"{name}")
        ax_col.plot(np.nanmean(use_["col_control"][sel], axis=0)[order], color="C0", ls=style)
    ax_row.set(xlabel="edited layer", ylabel="raw - edited readout")
    ax_row.legend(fontsize=8, ncol=2)
    ax_col.axvline(P - 0.5, color="k", lw=0.8, ls="--")
    ax_col.axvline(len(order) - slotter.suffix_len - 0.5, color="k", lw=0.8, ls="--")
    ax_col.set(xlabel="slot in reading order (prefix | sentence | template, last = readout); all 36 layers edited at that slot",
               ylabel="raw - edited readout")
    ax_col.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "flow_cells_row_column.png", dpi=130)
    print("saved figures", flush=True)


def plot_sentences(tok, selected, slotter, examples):
    """Use map for individual sentences: layer x actual token, one panel per sentence (indices into the 40-prompt sample)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    test, use_ = selected["test"], np.load(USE_OUT)
    pick = sample_prompts(test, int(len(use_["labels"]) // 2))
    P = slotter.prefix_len
    panels = []
    for n in examples:
        sentence = test["sentences"][pick[n]]
        ids = tok(format_prompt(tok, sentence), add_special_tokens=False)["input_ids"]
        T = len(ids)
        slots = P + (T - 1 - np.arange(P, T))
        labels_ = [tok.decode([i]).replace("\n", "\\n") for i in ids[P:]]
        panels.append((sentence, int(use_["labels"][n]), use_["cell"][n][:, slots], labels_))
    bound = max(np.nanmax(np.abs(m)) for _, _, m, _ in panels)
    norm = SymLogNorm(linthresh=0.1, vmin=-bound, vmax=bound)
    fig, axes = plt.subplots(len(panels), 1, figsize=(15, 6.2 * len(panels)))
    for ax, (sentence, label, data, tokens) in zip(np.atleast_1d(axes), panels):
        im = ax.imshow(data, aspect="auto", origin="lower", cmap="RdBu_r", norm=norm)
        ax.set_title(f"{'FUNNY' if label else 'PLAIN'}: {sentence.strip()!r}", loc="left", fontsize=11)
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=8)
        ax.set_ylabel("layer")
        ax.axvline(len(tokens) - slotter.suffix_len - 0.5, color="k", lw=0.8, ls="--")
        cb = fig.colorbar(im, ax=ax, pad=0.01)
        ticks = [t for t in (-3, -1, -0.3, -0.1, 0, 0.1, 0.3, 1, 3) if abs(t) <= bound]
        cb.set_ticks(ticks)
        cb.set_ticklabels([str(t) for t in ticks])
        cb.set_label("raw - edited readout")
    fig.tight_layout()
    out = FIGURES / "flow_cells_sentences.png"
    fig.savefig(out, dpi=130)
    print("saved", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("fit", "read", "use", "plot", "sentence", "all"), default="all")
    parser.add_argument("--examples", type=int, nargs="+", default=[28, 12], help="indices into the 40-prompt sample")
    parser.add_argument("--n-prompts", type=int, default=40)
    args = parser.parse_args()
    seed_all()
    model, tok = load_model("left", FP32) if args.stage not in ("plot", "sentence") else (None, None)
    rows = load_data_rows()
    if args.stage in ("plot", "sentence"):
        from transformers import AutoTokenizer
        from erase_sweep import MODEL_PATH
        tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    selected, slotter, _, _ = setup(tok, rows)
    if args.stage in ("fit", "all"):
        fit(model, tok, selected, slotter)
    if args.stage in ("read", "all"):
        read(model, tok, selected, slotter)
    if args.stage in ("use", "all"):
        use(model, tok, selected, slotter, args.n_prompts)
    if args.stage in ("plot", "all"):
        plot(slotter)
    if args.stage == "sentence":
        plot_sentences(tok, selected, slotter, args.examples)


if __name__ == "__main__":
    main()
