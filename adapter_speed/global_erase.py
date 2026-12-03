"""ONE bank of erasers for all tasks and all phrasings: one rank-one map per (layer, aligned token slot), applied to every prompt token.

No task id and no template id ever selects a map. Slots are keyed only by where a token sits in the chat prompt:

  structured : instruction tokens before the item by offset from the start of the user message, item tokens by offset from the item end,
               everything after the item (format instruction, chat tail) by offset from the sequence end
  user_end   : the simple baseline, every user-message token by offset from the sequence end
  system tokens are identical in every prompt, so they carry no contrast and are never edited (an estimator fact, reported).

Fit label = "this prompt carries humor": detect/compare/locate/transform/explain by the humor of the item text, produce by whether the
instruction asks for a funny punchline (paired data, produce_pairs.jsonl). The task id is used ONLY as an estimation weight: the
direction of a slot is the mean over tasks of the per-task class-mean difference, so a task that dominates the sample or the length
mix at a slot cannot turn the direction into a task detector.

  venv/bin/python -u adapter_speed/global_erase.py --stage inspect|fit|diagnose
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data" / "build"))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from multitask_erase import FIT, batches  # noqa: E402
from multitask_prompts import anatomy, chat_text, item_strings  # noqa: E402
from produce_pairs import ARMS, BENCH, render_arm  # noqa: E402
from schema import TEMPLATES  # noqa: E402
from text_utils import read_json  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402

ART = HERE / "artifacts"
BANK = ART / "global_bank.pt"
TASKS = ["detect", "compare", "locate", "produce", "transform", "explain"]
N_LAYERS = 36
MIN_CLASS = 20          # pooled examples per class a slot needs
MIN_TASK_CLASS = 5      # per-task examples per class for that task to vote on a slot
FIT_PER_CELL, DIAG_PER_CELL = 100, 20   # per (task, template, label); produce pairs are rendered in all six templates
FIT_BATCH = 12
LAYOUTS = ("structured", "user_end")


# ------------------------------------------------------------------ rows
def item_texts(fields):
    return {fields[k] for k in ("text", "text_a", "text_b", "material", "setup") if k in fields}


def pair_rows(split):
    """Every pair of the split rendered in all six templates and both arms (label 1 = the instruction asks for humor)."""
    rows, seen = [], set()
    for line in open(BENCH / "produce_pairs.jsonl"):
        src = json.loads(line)
        if src["meta"]["split"] != split or src["meta"]["pair_id"] in seen or src["meta"]["condition"] != ARMS[0]:
            continue
        seen.add(src["meta"]["pair_id"])
        for arm in ARMS:
            for template_id in range(len(TEMPLATES["produce"])):
                prompt, fields = render_arm(arm, template_id, src["inputs"]["setup"], src["inputs"]["mechanism"], src["meta"]["max_words"])
                rows.append({"id": f"{src['meta']['pair_id']}-{arm}-t{template_id}", "task": "produce", "template_id": template_id,
                             "label": int(arm == ARMS[0]), "prompt": prompt, "fields": fields})
    return rows


def pool_rows():
    """(fit rows, held-out rows): per (task, template, label) the first FIT_PER_CELL rows fit, the last DIAG_PER_CELL rows whose item
    text never occurs in a fit row are held out; produce comes from the paired data, split by pair."""
    groups = defaultdict(list)
    for line in open(FIT / "fit_prompts.jsonl"):
        r = json.loads(line)
        groups[(r["task"], r["template_id"], r["label"])].append(r)
    fit, held = [], []
    for key in sorted(groups):
        fit += groups[key][:FIT_PER_CELL]
    fit_texts = set().union(*(item_texts(r["fields"]) for r in fit))
    for key in sorted(groups):
        clean = [r for r in groups[key][FIT_PER_CELL:] if not item_texts(r["fields"]) & fit_texts]
        held += clean[-DIAG_PER_CELL:]
    rows_fit, rows_held = fit + pair_rows("fit"), held + pair_rows("eval")
    for rows in (rows_fit, rows_held):
        random.Random(0).shuffle(rows)
    return rows_fit, rows_held


def user_starts(tok, rows):
    out = []
    for r in rows:
        text = chat_text(tok, r["prompt"])
        start = text.find(r["prompt"])
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        out.append(next(i for i, (_, b) in enumerate(offsets) if b > start))
    return out


def region_spans(tok, rows):
    """[(n_tokens, user_start, item_start, item_end)] per row in unpadded chat-token indices."""
    return [(n, u, s, e) for (n, s, e), u in zip(anatomy(tok, rows), user_starts(tok, rows))]


# ------------------------------------------------------------------ slots
class SharedLayout:
    """Slot space of one bank: blocks of offsets (caps), one null slot. Nothing here depends on task or template."""
    def __init__(self, keying, caps):
        self.keying, self.caps = keying, caps
        self.base, total = {}, 0
        for block, cap in caps.items():
            self.base[block], total = total, total + cap
        self.null, self.n_slots = total, total + 1

    def to_json(self):
        return {"keying": self.keying, "caps": self.caps}


class SharedSlotter:
    """Callable(mask) -> slot per token; per-batch spans are set with set_batch (same interface as multitask_erase.RegionSlotter)."""
    def __init__(self, layout, strict=True):
        self.layout, self.strict = layout, strict

    def set_batch(self, rows, spans, device):
        t = lambda i: torch.tensor([s[i] for s in spans], device=device).unsqueeze(1)  # noqa: E731
        self.user, self.start, self.end = t(1), t(2), t(3)

    def __call__(self, mask):
        mask, layout = mask.bool(), self.layout
        position = (mask.long().cumsum(1) - 1).clamp(min=0)
        from_end = mask.long().sum(1, keepdim=True) - 1 - position
        null = torch.full_like(position, layout.null)
        if layout.keying == "user_end":
            region = [(position >= self.user, "user", from_end)]
        else:
            region = [((position >= self.user) & (position < self.start), "pre", position - self.user),
                      ((position >= self.start) & (position < self.end), "item", self.end - 1 - position),
                      (position >= self.end, "post", from_end)]
        slot, overflow = null, torch.zeros_like(mask)
        for inside, block, k in region:
            over = inside & (k >= layout.caps[block])
            overflow = overflow | (mask & over)
            slot = torch.where(mask & inside & ~over, layout.base[block] + k, slot)
        if self.strict and bool(overflow.any()):
            raise RuntimeError("prompt exceeds the fitted slot capacity; exclude it before evaluating")
        return slot


def fitted_caps(spans, labels, keying):
    """Per block the largest offset still supported by MIN_CLASS pooled examples of both classes."""
    labels = np.asarray(labels)
    lengths = {"pre": [s[2] - s[1] for s in spans], "item": [s[3] - s[2] for s in spans], "post": [s[0] - s[3] for s in spans],
               "user": [s[0] - s[1] for s in spans]}

    def cap(values):
        values, best = np.asarray(values), 0
        for k in range(1, int(values.max()) + 1):
            if all(((values >= k) & (labels == c)).sum() >= MIN_CLASS for c in (0, 1)):
                best = k
        return best
    blocks = ["user"] if keying == "user_end" else ["pre", "item", "post"]
    return {b: cap(lengths[b]) for b in blocks}


# ------------------------------------------------------------------ fit
def capture(model, layers):
    store, handles = {}, []
    for layer in layers:
        def hook(module, args, output, layer=layer):
            store[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    return store, handles


def fit_bank(model, tok, rows, spans, layouts, layers):
    """Task-balanced class means per (layout, layer, slot, task, label) from ONE forward pass per batch for all layouts."""
    dim, device = model.config.hidden_size, model.device
    task_index = {t: i for i, t in enumerate(TASKS)}
    sums = {k: {l: torch.zeros(lay.n_slots * len(TASKS) * 2, dim, device=device) for l in layers} for k, lay in layouts.items()}
    counts = {k: torch.zeros(lay.n_slots * len(TASKS) * 2, dtype=torch.long, device=device) for k, lay in layouts.items()}
    slotters = {k: SharedSlotter(lay, strict=False) for k, lay in layouts.items()}
    store, handles = capture(model, layers)
    try:
        for done, (idx, enc) in enumerate(batches(rows, spans, tok, FIT_BATCH)):
            enc = enc.to(device)
            mask = enc["attention_mask"].bool()
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            r, c = mask.nonzero(as_tuple=True)
            cell_of_row = torch.tensor([task_index[rows[i]["task"]] * 2 + rows[i]["label"] for i in idx], device=device)[r]
            for key, slotter in slotters.items():
                slotter.set_batch([rows[i] for i in idx], [spans[i] for i in idx], device)
                slot = slotter(mask)[r, c]
                keep = slot != layouts[key].null
                cell = slot[keep] * len(TASKS) * 2 + cell_of_row[keep]
                counts[key] += torch.bincount(cell, minlength=counts[key].numel())
                for layer in layers:
                    sums[key][layer].index_add_(0, cell, store[layer][r, c][keep].float())
            if done % 50 == 0:
                print(f"fit {done * FIT_BATCH}/{len(rows)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return {k: {l: sums[k][l].cpu() for l in layers} for k in layouts}, {k: v.cpu() for k, v in counts.items()}


def bank_from_sums(layout, sums, counts, layers):
    """Direction = unit task-averaged class-mean difference, center = task-averaged midpoint; strength 0 where a slot has no support."""
    n, t = layout.n_slots, len(TASKS)
    cnt = counts.view(n, t, 2).double()
    pooled_ok = (cnt.sum(1) >= MIN_CLASS).all(-1)                   # (n,) both classes pooled
    vote = (cnt >= MIN_TASK_CLASS).all(-1)                          # (n, t) tasks that vote at the slot
    usable = pooled_ok & vote.any(1)
    usable[layout.null] = False
    weight = vote.double() / vote.sum(1, keepdim=True).clamp(min=1)
    bank = {}
    for layer, total in sums.items():
        mean = total.view(n, t, 2, -1).double() / cnt.clamp(min=1)[..., None]
        diff = ((mean[:, :, 1] - mean[:, :, 0]) * weight[..., None]).sum(1)
        center = (((mean[:, :, 1] + mean[:, :, 0]) / 2) * weight[..., None]).sum(1)
        norm = diff.norm(dim=-1, keepdim=True)
        ok = usable & (norm[:, 0] > 1e-8)
        direction = torch.where(ok[:, None], diff / norm.clamp(min=1e-12), torch.zeros_like(diff))
        gen = torch.Generator().manual_seed(401 + layer)
        rand = torch.randn(diff.shape, generator=gen, dtype=torch.float64)
        rand = torch.where(ok[:, None], rand / rand.norm(dim=-1, keepdim=True), torch.zeros_like(rand))
        half_gap = (norm[:, 0] / 2).float().numpy()                 # class-mean level along the direction, for switching
        strength = ok.float().numpy()
        center = center.float().numpy()
        bank[layer] = {"real": {"center": center, "direction": direction.float().numpy(), "strength": strength, "level": half_gap},
                       "control": {"center": center, "direction": rand.float().numpy(), "strength": strength.copy(), "level": half_gap}}
    return bank


def stage_inspect():
    tok = __import__("multitask_prompts").load_tokenizer()
    fit, held = pool_rows()
    for name, rows in (("fit", fit), ("held-out", held)):
        spans = region_spans(tok, rows)
        by_task = defaultdict(list)
        for r in rows:
            by_task[r["task"]].append(r["label"])
        print(name, len(rows), {t: f"{len(v)} ({np.mean(v):.2f} humor)" for t, v in by_task.items()})
        if name == "fit":
            for keying in LAYOUTS:
                print(keying, "caps", fitted_caps(spans, [r["label"] for r in rows], keying))
    r, s = held[0], region_spans(tok, held[:1])[0]
    ids = tok(chat_text(tok, r["prompt"]), add_special_tokens=False)["input_ids"]
    n, u, a, b = s
    print("example", r["task"], "| system:", repr(tok.decode(ids[:u])[:80]), "| pre:", repr(tok.decode(ids[u:a])[:90]), "| item:", repr(tok.decode(ids[a:b])[:90]),
          "| post:", repr(tok.decode(ids[b:])[:60]))


def stage_fit(limit):
    seed_all()
    tok = __import__("multitask_prompts").load_tokenizer()
    rows, _ = pool_rows()
    rows = rows[:limit]
    spans = region_spans(tok, rows)
    labels = [r["label"] for r in rows]
    layouts = {k: SharedLayout(k, fitted_caps(spans, labels, k)) for k in LAYOUTS}
    print({k: (v.caps, v.n_slots) for k, v in layouts.items()}, flush=True)
    model, tok = load_model("left", FP32)
    layers = list(range(N_LAYERS))
    sums, counts = fit_bank(model, tok, rows, spans, layouts, layers)
    banks = {k: bank_from_sums(layouts[k], sums[k], counts[k], layers) for k in LAYOUTS}
    ART.mkdir(exist_ok=True)
    torch.save({"layouts": {k: v.to_json() for k, v in layouts.items()}, "banks": banks, "layers": layers, "n_fit": len(rows),
                "counts": {k: v.view(-1, len(TASKS), 2).numpy() for k, v in counts.items()}}, BANK)
    print("saved", BANK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("inspect", "fit"), required=True)
    parser.add_argument("--limit", type=int, default=10 ** 9)
    args = parser.parse_args()
    {"inspect": stage_inspect, "fit": lambda: stage_fit(args.limit)}[args.stage]()
