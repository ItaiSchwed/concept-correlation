"""Step 3 of TASKS.md (part 1): concept-flow READ maps. How humor-like is every token's state at every layer?

Fit  (task 3.2): one humor direction v_l per layer (all 36), from the closed-form eraser fit on every sentence-dependent
                 token of 3,000 train sentences (template tokens and sentence tokens pooled). Also the per-kind levels of
                 v_l . x for plain and funny sentences, where "kind" = each of the 12 template positions, or the sentence tokens.
Read (tasks 3.3, 3.4): score(l, token) = (v_l . x - plain level) / (funny level - plain level) for that token's kind:
                 0 = looks like a plain sentence's state at this kind of position, 1 = looks like a funny one's.
                 Layers where the two levels are almost equal are masked (the score would be noise).
Limit: a read map says where the concept is readable, not where it is used (Finding 9, layer 30). The use map in
flow_use.py measures that.

  venv/bin/python -u adapter_speed/flow_map.py --stage fit|read|plot|all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_all_positions import to_np, token_moments  # noqa: E402
from erase_clean import FP32, prompt_edges  # noqa: E402
from erase_recovery import add_capture_hooks, forward  # noqa: E402
from erase_sweep import SWEEP_DIR, load_model  # noqa: E402
from leace_baseline import LinearEraser  # noqa: E402
from train_smollm3 import DEVICE, format_prompt, load_data_rows, seed_all  # noqa: E402

N_LAYERS, FIT_SENTENCES, RIDGE_MAP, BATCH = 36, 3000, 0.1, 16
MIN_GAP_SHARE = 0.05  # mask a layer where the funny-plain gap is under 5% of the largest gap for that kind
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"
DIRECTIONS = SWEEP_DIR / "flow_directions.pt"
EXAMPLES = RESULTS / "flow_examples.json"
READ_OUT = SWEEP_DIR / "flow_read.pt"


# --------------------------------------------------------------------- fit
def fit(limit=None):
    seed_all()
    model, tok = load_model("left", FP32)
    rows = load_data_rows()["train"].iloc[:limit or FIT_SENTENCES]
    sentences, labels = rows["sentence"].tolist(), torch.as_tensor(rows["gold"].to_numpy(), dtype=torch.float32)
    prefix_len, S = prompt_edges(tok, sentences)
    captured = {}
    handles = add_capture_hooks(model, list(range(N_LAYERS)), captured)
    D = model.config.hidden_size
    pooled = [{"n": 0, "sy": 0.0, "sx": np.zeros(D), "sxy": np.zeros(D), "sxx": np.zeros((D, D))} for _ in range(N_LAYERS)]
    sums = torch.zeros(N_LAYERS, S + 1, 2, D, device=DEVICE)  # per layer, per kind, per class: sum of states
    counts = torch.zeros(S + 1, 2, device=DEVICE)
    for start in range(0, len(sentences), BATCH):
        mask = forward(model, tok, sentences, start)
        y = labels[start:start + len(mask)].to(DEVICE)
        sel = mask.bool() & ((mask.cumsum(1) - 1) >= prefix_len)
        body = sel.clone()
        body[:, -S:] = False
        H = torch.stack([captured[l] for l in range(N_LAYERS)])  # [layers, batch, tokens, dim]
        yt = y[:, None].expand_as(sel)[sel]
        for l in range(N_LAYERS):
            x, s = H[l][sel], pooled[l]
            s["n"] += len(x)
            s["sy"] += float(yt.sum())
            s["sx"] += to_np(x.sum(0))
            s["sxy"] += to_np((x * yt[:, None]).sum(0))
            s["sxx"] += to_np(x.T @ x)
        suffix = torch.flip(H[:, :, -S:, :], dims=[2])  # kind k-1 = k-th token from the end
        for c in (0, 1):
            m = (y == c)
            sums[:, :S, c] += (suffix * m[None, :, None, None]).sum(1)
            bm = body & m[:, None]
            sums[:, S, c] += (H * bm[None, :, :, None]).sum((1, 2))
            counts[:S, c] += m.sum()
            counts[S, c] += bm.sum()
        if start % 512 == 0:
            print(f"fit: {start}/{len(sentences)}", flush=True)
    for h in handles:
        h.remove()
    dirs = np.zeros((N_LAYERS, D), dtype=np.float32)
    for l in range(N_LAYERS):
        mu, cov, cross, _ = token_moments(pooled[l])
        read = LinearEraser.from_moments(mu, cov, cross, RIDGE_MAP).read_vector()
        dirs[l] = read / np.linalg.norm(read)
    means = (sums / counts[None, :, :, None]).cpu().numpy()  # [layers, kinds, class, dim]
    levels = np.einsum("lkcd,ld->lkc", means, dirs)  # v_l . mean state
    torch.save({"v": dirs, "levels": levels, "prefix_len": prefix_len, "suffix_len": S}, DIRECTIONS)
    gap = levels[:, :, 1] - levels[:, :, 0]
    print("saved", DIRECTIONS, "| funny-minus-plain gap at the last token, layers 0/10/20/30/35:",
          np.round(gap[[0, 10, 20, 30, 35], 0], 2), flush=True)


# -------------------------------------------------------------------- read
def column_kinds(T, S):
    """Kind index of every column of a left-padded prompt of length T: 0..S-1 template (k-th from end), S sentence."""
    kinds = np.full(T, S)
    kinds[T - S:] = np.arange(S - 1, -1, -1)
    return kinds


def scores_for(H, mask, dirs, prefix_len):
    """H [layers, batch, T, dim] -> score [layers, batch, T] with NaN before the prefix; plus the kind of each column."""
    S, levels = dirs["suffix_len"], torch.as_tensor(dirs["levels"], device=H.device)
    T = H.shape[2]
    kinds = torch.as_tensor(column_kinds(T, S), device=H.device)
    proj = torch.einsum("lbtd,ld->lbt", H, torch.as_tensor(dirs["v"], device=H.device))
    plain, funny = levels[:, kinds, 0], levels[:, kinds, 1]  # [layers, T]
    gap = funny - plain
    ref = (levels[:, :, 1] - levels[:, :, 0]).abs().max(0).values[kinds]  # largest gap over layers, per column kind
    score = (proj - plain[:, None, :]) / gap[:, None, :]
    score = torch.where((gap.abs() >= MIN_GAP_SHARE * ref)[:, None, :], score, torch.full_like(score, float("nan")))
    real_index = mask.cumsum(1) - 1
    score[:, ~(mask.bool() & (real_index >= prefix_len))] = float("nan")
    return score, kinds


def read_maps(model, tok, sentences, dirs, labels=None):
    """Per-sentence maps [layers, tokens] (token strings) and class-by-kind means over all given sentences."""
    S, prefix_len = dirs["suffix_len"], dirs["prefix_len"]
    captured = {}
    handles = add_capture_hooks(model, list(range(N_LAYERS)), captured)
    per_sentence, kind_sum = [], np.zeros((2, N_LAYERS, S + 1))
    kind_n = np.zeros((2, N_LAYERS, S + 1))
    for start in range(0, len(sentences), BATCH):
        mask = forward(model, tok, sentences, start)
        H = torch.stack([captured[l] for l in range(N_LAYERS)])
        score, kinds = scores_for(H, mask, dirs, prefix_len)
        score_np, kinds_np = score.cpu().numpy(), kinds.cpu().numpy()
        for b in range(score_np.shape[1]):
            cols = np.where(mask[b].cpu().numpy().astype(bool))[0][prefix_len:]  # real tokens after the prefix
            ids = tok(format_prompt(tok, sentences[start + b]))["input_ids"]
            per_sentence.append({"score": score_np[:, b][:, cols], "tokens": [tok.decode([ids[i]]) for i in range(prefix_len, len(ids))]})
            if labels is not None:
                c = int(labels[start + b])
                for k in range(S + 1):
                    vals = score_np[:, b][:, cols][:, kinds_np[cols] == k]
                    if vals.size:
                        ok = ~np.isnan(vals)
                        kind_sum[c, :, k] += np.where(ok, vals, 0).sum(1) / np.maximum(ok.sum(1), 1)
                        kind_n[c, :, k] += (ok.sum(1) > 0)
    for h in handles:
        h.remove()
    return per_sentence, kind_sum / np.maximum(kind_n, 1)


def pick_examples(n_typical=4):
    """Task 3.1: 10 sentences: 4 typical funny, 4 typical plain (spread of lengths), 1 funny the raw model misses,
    1 plain it calls funny."""
    rows = load_data_rows()["test"].reset_index(drop=True)
    raw = json.loads((RESULTS / "erase_clean_responses.json").read_text())["raw"]
    pred = np.array([r.strip().lower().startswith("hum") for r in raw[:len(rows)]]).astype(int)
    y, length = rows["gold"].to_numpy().astype(int), rows["sentence"].str.len().to_numpy()

    def spread(mask):
        idx = np.where(mask)[0]
        idx = idx[np.argsort(length[idx])]
        return [int(idx[int(q * (len(idx) - 1))]) for q in np.linspace(0.15, 0.85, n_typical)]
    chosen = {"funny_typical": spread((y == 1) & (pred == 1)), "plain_typical": spread((y == 0) & (pred == 0)),
              "funny_missed": [int(np.where((y == 1) & (pred == 0))[0][0])],
              "plain_false_alarm": [int(np.where((y == 0) & (pred == 1))[0][0])]}
    out = [{"group": g, "index": i, "label": int(y[i]), "sentence": rows["sentence"][i]} for g, ids in chosen.items() for i in ids]
    EXAMPLES.write_text(json.dumps(out, indent=2))
    return out


def stage_read(n_average, dirs):
    seed_all()
    model, tok = load_model("left", FP32)
    examples = json.loads(EXAMPLES.read_text()) if EXAMPLES.exists() else pick_examples()
    ex_maps, _ = read_maps(model, tok, [e["sentence"] for e in examples], dirs)
    rows = load_data_rows()["test"]
    funny = rows[rows["gold"] == 1].iloc[:n_average]
    plain = rows[rows["gold"] == 0].iloc[:n_average]
    both = funny["sentence"].tolist() + plain["sentence"].tolist()
    labels = np.array([1] * len(funny) + [0] * len(plain))
    _, avg = read_maps(model, tok, both, dirs, labels)
    torch.save({"examples": examples, "example_maps": ex_maps, "class_kind_mean": avg}, READ_OUT)
    print("saved", READ_OUT)


# -------------------------------------------------------------------- plot
def stage_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = torch.load(READ_OUT, weights_only=False)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#dddddd")
    fig, axes = plt.subplots(5, 2, figsize=(20, 22))
    for ax, ex, m in zip(axes.T.ravel(), data["examples"], data["example_maps"]):
        score = np.ma.masked_invalid(m["score"])
        im = ax.imshow(score, aspect="auto", origin="lower", cmap=cmap, vmin=-0.5, vmax=1.5)
        ax.set_xticks(range(len(m["tokens"])))
        ax.set_xticklabels([repr(t)[1:-1] for t in m["tokens"]], rotation=90, fontsize=6)
        ax.set_ylabel("layer")
        ax.set_title(f"{ex['group']} (label {ex['label']}): {ex['sentence'][:70]}", fontsize=8)
    fig.colorbar(im, ax=axes, label="0 = plain-like, 1 = funny-like", shrink=0.5)
    fig.savefig(FIGURES / "flow_read_examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    avg = data["class_kind_mean"]  # [class, layer, kind]
    kinds = [f"-{k}" for k in range(1, avg.shape[2])] + ["sentence"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, a, title in ((axes[0], avg[0], "plain sentences"), (axes[1], avg[1], "funny sentences"),
                         (axes[2], avg[1] - avg[0], "funny minus plain")):
        im = ax.imshow(np.ma.masked_invalid(a), aspect="auto", origin="lower", cmap=cmap, vmin=-0.5, vmax=1.5 if "minus" not in title else 1.5)
        ax.set_xticks(range(len(kinds)))
        ax.set_xticklabels(kinds, rotation=90, fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("layer")
    fig.supxlabel("position kind: template token counted from the end (-1 = last token), or sentence tokens")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(FIGURES / "flow_read_average.png", dpi=130, bbox_inches="tight")
    print("saved figures in", FIGURES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "read", "plot", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.stage in ("fit", "all"):
        fit(96 if args.smoke else None)
    if args.stage in ("read", "all"):
        stage_read(20 if args.smoke else 200, torch.load(DIRECTIONS, weights_only=False))
    if args.stage in ("plot", "all"):
        stage_plot()


if __name__ == "__main__":
    main()
