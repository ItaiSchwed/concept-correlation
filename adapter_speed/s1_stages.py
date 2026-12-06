"""S1 stages: train m0 / m1 / m2 in ONE pass over the frozen model, offline check on test states, behavioural run.

S1 = random split: train = fit_prompts (all 6 templates of all 5 tasks), test = benchmark items (all 6 templates, sentence-disjoint,
checked by s1_check_split.py). Nothing else is held out.

  (all of: add --tag NAME for separate checkpoint/result files, --max-tokens N to cap tokens per layer per batch; default = every token)
  venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage smoke
  venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage train [--steps N]        (resumable)
  venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage offline --split test|train
  venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage behave --models m1
"""
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_student_stages as old  # noqa: E402  (StudentWall + the shared behavioural evaluation)
import contextual_teacher as ct  # noqa: E402
import multitask_erase as mt  # noqa: E402
import s1_student as s1  # noqa: E402
from multitask_prompts import anatomy, chat_text  # noqa: E402

LAYERS = list(range(s1.N_LAYERS))
BATCH_SIZE, SAVE_EVERY, SEED = 6, 50, 0
MAX_TOKENS = None                 # tokens per layer per batch fed to the students; None = every slotted usable token
SUFFIX = ""                       # "--tag full" writes s1_students_full.pt etc. so earlier results are never overwritten
LR = {"m0": 1e-3, "m1": 2e-4, "m2": 2e-4}
CHECKPOINT = mt.ART / f"s1_students{SUFFIX}.pt"
RESULTS = ct.RUNS.parent


# ------------------------------------------------------------------ data and capture
def load_train_rows():
    return [json.loads(line) for line in open(mt.FIT / "fit_prompts.jsonl")]


def make_batches(spans):
    """Length-bucketed for padding efficiency, but the ORDER of batches is shuffled (the old trainer went shortest to longest)."""
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    batches = [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
    random.Random(SEED).shuffle(batches)
    return batches


def encode(tok, rows, device):
    return tok([chat_text(tok, r["prompt"]) for r in rows], return_tensors="pt", padding=True,
               add_special_tokens=False).to(device)


class Capture:
    """Runs a batch through the frozen model and returns, per layer, the pre-edit states of slotted usable tokens (+ their slot ids)."""
    def __init__(self, model, layout, usable, max_tokens=None):
        self.model, self.layout, self.usable, self.max_tokens = model, layout, usable, max_tokens
        self.slotter = mt.RegionSlotter(layout, strict=False)
        self.index, self.states, self.handles = {}, {}, []
        for layer in LAYERS:
            self.handles.append(model.model.layers[layer].register_forward_hook(self._hook(layer)))

    def _hook(self, layer):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            rows, cols, _ = self.index[layer]
            self.states[layer] = hidden[rows, cols].detach()
        return hook

    def run(self, rows, spans, enc):
        mask = enc["attention_mask"].bool()
        self.slotter.set_batch(rows, spans, mask.device)
        r, c = mask.nonzero(as_tuple=True)
        slots = self.slotter(mask)[r, c]
        for layer in LAYERS:
            ok = (slots != self.layout.null) & self.usable[layer][slots.clamp(max=self.usable[layer].numel() - 1)]
            idx = ok.nonzero().flatten()
            if self.max_tokens and len(idx) > self.max_tokens:
                idx = idx[torch.randperm(len(idx), device=idx.device)[:self.max_tokens]]
            self.index[layer] = (r[idx], c[idx], slots[idx])
        with torch.inference_mode():
            self.model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
        return {layer: (self.states[layer].clone().float(), self.index[layer][2]) for layer in LAYERS}

    def close(self):
        for handle in self.handles:
            handle.remove()


def gather_targets(targets, layer, slots, device):
    s = slots.cpu()
    return targets[layer]["direction"][s].to(device), targets[layer]["p"][s].to(device)


def setup(names, load_weights=False):
    """Everything a stage needs: frozen model, teacher targets, per-layer units, and the students (optionally with trained weights)."""
    mt.seed_all()
    blob, targets, m, sigma = s1.load_targets()
    model, tok = mt.load_model("left", mt.FP32)
    dev = model.device
    students = {n: s1.build(n, targets, m, sigma).to(dev) for n in names}
    trained = 0
    if load_weights:
        saved = torch.load(CHECKPOINT, map_location=dev, weights_only=False)
        trained = saved["batches"]
        for n in names:
            students[n].load_state_dict(saved["students"][n])
            students[n].eval()
    return SimpleNamespace(targets=targets, sigma=sigma.to(dev), model=model, tok=tok, dev=dev, layout=mt.load_layout(blob),
                           usable={layer: targets[layer]["usable"].to(dev) for layer in LAYERS}, students=students, trained=trained)


# ------------------------------------------------------------------ train
def train(names, steps=None):
    ctx = setup(names)
    targets, sigma, model, tok, dev, students = ctx.targets, ctx.sigma, ctx.model, ctx.tok, ctx.dev, ctx.students
    opts = {n: torch.optim.AdamW(students[n].parameters(), lr=LR[n], weight_decay=1e-4) for n in names}
    done = 0
    if CHECKPOINT.exists():
        saved = torch.load(CHECKPOINT, map_location=dev, weights_only=False)
        for n in names:
            students[n].load_state_dict(saved["students"][n])
            opts[n].load_state_dict(saved["opts"][n])
        done = saved["batches"]
        print(f"resume at batch {done}", flush=True)

    def save(count):
        torch.save({"students": {n: students[n].state_dict() for n in names}, "opts": {n: opts[n].state_dict() for n in names},
                    "batches": count}, CHECKPOINT)

    rows = load_train_rows()
    spans = anatomy(tok, rows)
    batches = make_batches(spans)
    capture = Capture(model, ctx.layout, ctx.usable, MAX_TOKENS)
    try:
        for no, ids in enumerate(batches):
            if no < done:
                continue
            batch, batch_spans = [rows[i] for i in ids], [spans[i] for i in ids]
            states = capture.run(batch, batch_spans, encode(tok, batch, dev))
            for n in names:
                opts[n].zero_grad(set_to_none=True)
            stats = {n: {"loss": 0.0, "erase": 0.0, "cos": 0.0} for n in names}
            used = [layer for layer in LAYERS if len(states[layer][1])]
            for layer in used:
                x, slots = states[layer]
                d_t, p_t = gather_targets(targets, layer, slots, dev)
                for n in names:
                    loss, info = s1.distill_loss(students[n], x, layer, d_t, p_t, sigma[layer])
                    (loss / len(used)).backward()
                    stats[n]["loss"] += float(loss.detach()) / len(used)
                    stats[n]["erase"] += info["erase"] / len(used)
                    stats[n]["cos"] += info["cos"] / len(used)
            for n in names:
                torch.nn.utils.clip_grad_norm_(students[n].parameters(), 1.0)
                opts[n].step()
            done = no + 1
            if done % 10 == 0:
                print(f"batch={done}/{len(batches)} " + " | ".join(
                    f"{n} loss={stats[n]['loss']:.3f} erase_miss={stats[n]['erase']:.3f} cos_gap={stats[n]['cos']:.3f}" for n in names), flush=True)
            if done % SAVE_EVERY == 0:
                save(done)
            if steps and done >= steps:
                break
    finally:
        capture.close()
    save(done)
    print("saved", CHECKPOINT, "batches", done, flush=True)


# ------------------------------------------------------------------ offline check (no generation)
def offline(names, split):
    ctx = setup(names, load_weights=True)
    targets, sigma, model, tok, dev, students = ctx.targets, ctx.sigma, ctx.model, ctx.tok, ctx.dev, ctx.students
    rows = ct.eval_rows() if split == "test" else random.Random(1).sample(load_train_rows(), 400)
    spans = anatomy(tok, rows)
    capture = Capture(model, ctx.layout, ctx.usable, MAX_TOKENS)
    miss = {n: {k: np.zeros((s1.N_LAYERS, 2)) for k in range(3)} for n in names}   # [layer] -> (sum miss, sum energy)
    cos = {n: np.zeros((s1.N_LAYERS, 2)) for n in names}
    perr = {n: [[] for _ in range(3)] for n in names}
    try:
        with torch.no_grad():
            for ids in make_batches(spans):
                batch, batch_spans = [rows[i] for i in ids], [spans[i] for i in ids]
                states = capture.run(batch, batch_spans, encode(tok, batch, dev))
                for layer in LAYERS:
                    x, slots = states[layer]
                    if not len(slots):
                        continue
                    d_t, p_t = gather_targets(targets, layer, slots, dev)
                    for n in names:
                        d_s, p_s = students[n](x, layer)
                        for k in range(3):
                            num, den = s1.edit_terms(x, d_s, p_s[:, k], d_t, p_t[:, k])
                            miss[n][k][layer] += (float(num), float(den))
                            perr[n][k].append(((p_s[:, k] - p_t[:, k]) / sigma[layer]).abs().cpu())
                        cos[n][layer] += (float((d_s * d_t).sum(-1).sum()), len(x))
    finally:
        capture.close()
    report = {"split": split, "rows": len(rows), "trained_batches": ctx.trained, "models": {}}
    for n in names:
        ratio = [miss[n][k][:, 0] / np.maximum(miss[n][k][:, 1], 1e-9) for k in range(3)]
        bands = {"L0-11": slice(0, 12), "L12-23": slice(12, 24), "L24-35": slice(24, 36)}
        report["models"][n] = {
            "edit_miss_ratio_erase_1pct_99pct": [round(float(r.mean()), 3) for r in ratio],
            "edit_miss_ratio_erase_by_band": {b: round(float(ratio[0][s].mean()), 3) for b, s in bands.items()},
            "mean_cosine_to_teacher": round(float(cos[n][:, 0].sum() / cos[n][:, 1].sum()), 3),
            "median_abs_scalar_error_in_sigma_erase_1pct_99pct": [round(float(torch.cat(perr[n][k]).median()), 3) for k in range(3)]}
        print(n, json.dumps(report["models"][n]), flush=True)
    path = RESULTS / f"s1_offline_{split}{SUFFIX}.json"
    path.write_text(json.dumps(report, indent=2))
    print("wrote", path, "(edit miss ratio: 0 = same edit as the teacher, 1 = no better than no edit)", flush=True)


# ------------------------------------------------------------------ behaviour (generation)
def behave(names):
    ctx = setup(names, load_weights=True)
    for n in names:
        old.evaluate_student(s1.LegacyView(ctx.students[n]), f"s1{SUFFIX}_{n}", ctx.model, ctx.tok, ctx.layout, ctx.targets)


def smoke():
    ctx = setup(list(s1.MODELS))
    targets, sigma, model, tok, dev = ctx.targets, ctx.sigma, ctx.model, ctx.tok, ctx.dev
    for n, student in ctx.students.items():
        layer = 17
        use = targets[layer]["usable"].nonzero().flatten()[:12].cpu()
        x = torch.randn(len(use), s1.DIM, device=dev) * 3
        d_t, p_t = targets[layer]["direction"][use].to(dev), targets[layer]["p"][use].to(dev)
        loss, info = s1.distill_loss(student, x, layer, d_t, p_t, sigma[layer])
        loss.backward()
        d, p = student(x, layer)
        legacy_d, centre, t01, t99 = s1.LegacyView(student)(x, torch.full((len(x),), layer))
        z = ((x - centre) * legacy_d).sum(-1)
        direct = x - ((x * d).sum(-1, keepdim=True) - p[:, 1:2]) * d
        legacy = x - (z - t01).unsqueeze(-1) * legacy_d
        print(n, "loss", round(float(loss), 3), info, "params", sum(q.numel() for q in student.parameters()),
              "legacy==direct", bool(torch.allclose(direct, legacy, atol=1e-3 * float(x.abs().max()))), flush=True)
    capture = Capture(model, ctx.layout, ctx.usable)
    rows = load_train_rows()[:6]
    states = capture.run(rows, anatomy(tok, rows), encode(tok, rows, dev))
    print("captured tokens per layer (first batch):", [len(states[l][1]) for l in (0, 17, 35)], flush=True)
    capture.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "train", "offline", "behave"), required=True)
    parser.add_argument("--models", default=",".join(s1.MODELS))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--tag", default="", help="suffix for checkpoint / result files, e.g. full")
    parser.add_argument("--max-tokens", type=int, default=0, help="per layer per batch cap on training tokens; 0 = use every token")
    args = parser.parse_args()
    SUFFIX = f"_{args.tag}" if args.tag else ""
    CHECKPOINT = mt.ART / f"s1_students{SUFFIX}.pt"
    MAX_TOKENS = args.max_tokens or None
    names = args.models.split(",")
    {"smoke": smoke, "train": lambda: train(names, args.steps), "offline": lambda: offline(names, args.split),
     "behave": lambda: behave(names)}[args.stage]()
