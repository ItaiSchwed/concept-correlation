"""S1 readout stages: train the plain (w, beta0) MLP in ONE pass over the frozen model, offline check on test states, behavioural run.

Same S1 split as s1_stages.py (train = fit_prompts, test = benchmark items, sentence-disjoint).  Reuses its data capture.  Old results and
checkpoints (s1_students*.pt, s1_offline_*.json) are never touched: this writes s1_readout*.pt and s1_readout_offline_*.json.

  venv/bin/python -W ignore -u adapter_speed/s1_readout_stages.py --stage smoke
  venv/bin/python -W ignore -u adapter_speed/s1_readout_stages.py --stage train [--steps N] [--hidden 1024 --depth 2 --beta-hidden 128]   (resumable)
  venv/bin/python -W ignore -u adapter_speed/s1_readout_stages.py --stage offline --split test|train
  venv/bin/python -W ignore -u adapter_speed/s1_readout_stages.py --stage behave
(add --tag NAME for separate checkpoint / result files; --max-tokens N caps training tokens per layer per batch, default every token)
"""
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_student_stages as old  # noqa: E402  (StudentWall + the shared behavioural evaluation)
import contextual_teacher as ct  # noqa: E402
import multitask_erase as mt  # noqa: E402
import s1_noise_ceiling as noise  # noqa: E402  (half-data teachers, used as reference rows)
import s1_readout as rd  # noqa: E402
import s1_readout_metrics as rm  # noqa: E402
import s1_stages as base  # noqa: E402  (Capture, batching, encoding, train rows)
from multitask_prompts import anatomy  # noqa: E402

LAYERS = base.LAYERS
LR, WARMUP, SAVE_EVERY = 3e-4, 100, 50          # from scratch (no zero-initialised warm start), so a short linear warm-up
SUFFIX = ""
CHECKPOINT = mt.ART / "s1_readout.pt"
RESULTS = base.RESULTS
RANDOM_SEED = 9107                               # same random directions as the behavioural control


def setup(config, load_weights=False):
    """Frozen model, teacher targets, the student.  If a checkpoint exists its config wins (so resume / offline / behave rebuild the same net)."""
    mt.seed_all()
    blob, targets, scale = rd.load_targets()
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False) if CHECKPOINT.exists() else None
    if load_weights and saved is None:
        raise FileNotFoundError(CHECKPOINT)
    config = saved["config"] if saved else config
    model, tok = mt.load_model("left", mt.FP32)
    student = rd.Readout(scale, **config).to(model.device)
    trained = 0
    if load_weights:
        student.load_state_dict(saved["student"])
        student.eval()
        trained = saved["batches"]
    return SimpleNamespace(targets=targets, model=model, tok=tok, dev=model.device, layout=mt.load_layout(blob), student=student, saved=saved,
                           config=config, trained=trained, usable={layer: targets[layer]["usable"].to(model.device) for layer in LAYERS})


# ------------------------------------------------------------------ train
def train(config, steps=None, max_tokens=None):
    ctx = setup(config)
    targets, model, tok, dev, student = ctx.targets, ctx.model, ctx.tok, ctx.dev, ctx.student
    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=1e-4)
    done = 0
    if ctx.saved:
        student.load_state_dict(ctx.saved["student"])
        opt.load_state_dict(ctx.saved["opt"])
        done = ctx.saved["batches"]
        print(f"resume at batch {done} with config {ctx.config}", flush=True)
    print("parameters by component:", rd.parameter_counts(student), flush=True)

    def save(count):
        torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "batches": count, "config": ctx.config}, CHECKPOINT)

    rows = base.load_train_rows()
    spans = anatomy(tok, rows)
    batches = base.make_batches(spans)
    capture = base.Capture(model, ctx.layout, ctx.usable, max_tokens)
    try:
        for no, ids in enumerate(batches):
            if no < done:
                continue
            for group in opt.param_groups:
                group["lr"] = LR * min(1.0, (no + 1) / WARMUP)
            batch, batch_spans = [rows[i] for i in ids], [spans[i] for i in ids]
            states = capture.run(batch, batch_spans, base.encode(tok, batch, dev))
            opt.zero_grad(set_to_none=True)
            stats = {"loss": 0.0, "erase": 0.0, "cos": 0.0, "reading": 0.0}
            used = [layer for layer in LAYERS if len(states[layer][1])]
            for layer in used:
                x, slots = states[layer]
                w_t, beta_t = rd.teacher_readout(targets, layer, slots, dev)
                loss, info = rd.distill_loss(student, x, layer, w_t, beta_t)
                (loss / len(used)).backward()
                stats["loss"] += float(loss.detach()) / len(used)
                for key, value in info.items():
                    stats[key] += value / len(used)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            done = no + 1
            if done % 10 == 0:
                print(f"batch={done}/{len(batches)} loss={stats['loss']:.3f} erase_miss={stats['erase']:.3f} cos_gap={stats['cos']:.3f} "
                      f"reading={stats['reading']:.3f}", flush=True)
            if done % SAVE_EVERY == 0:
                save(done)
            if steps and done >= steps:
                break
    finally:
        capture.close()
    save(done)
    print("saved", CHECKPOINT, "batches", done, flush=True)


# ------------------------------------------------------------------ offline check (no generation)
def load_halves():
    """{row: {layer: (direction [S,D], position p0 [S], valid [S])}} for the two half-data teachers."""
    out = {}
    for name in "AB":
        maps = torch.load(noise.HALF(name), weights_only=False)["maps"]
        out[f"half_{name}"] = {layer: (m["direction"], (m["center"] * m["direction"]).sum(-1), m["strength"] > 0) for layer, m in maps.items()}
    return out


def half_edit(halves, row, layer, slots, x):
    """Erase edit of a half-data teacher on these tokens: (u, a); slots it could not fit get no edit."""
    direction, p0, valid = halves[row][layer]
    s = slots.cpu()
    ok = valid[s].to(x.device)
    u = direction[s].to(x.device) * ok.unsqueeze(-1)
    return u, ((x * u).sum(-1) - p0[s].to(x.device)) * ok


def offline(split, max_tokens=None):
    ctx = setup(None, load_weights=True)
    targets, model, tok, dev, student = ctx.targets, ctx.model, ctx.tok, ctx.dev, ctx.student
    rows = ct.eval_rows() if split == "test" else random.Random(1).sample(base.load_train_rows(), 400)
    spans = anatomy(tok, rows)
    halves = load_halves()
    random_dirs = torch.nn.functional.normalize(torch.randn(rd.N_LAYERS, rd.DIM, generator=torch.Generator().manual_seed(RANDOM_SEED)), dim=-1).to(dev)
    meter = rm.Meter()
    capture = base.Capture(model, ctx.layout, ctx.usable, max_tokens)
    try:
        with torch.no_grad():
            for ids in base.make_batches(spans):
                batch, batch_spans = [rows[i] for i in ids], [spans[i] for i in ids]
                states = capture.run(batch, batch_spans, base.encode(tok, batch, dev))
                for layer in LAYERS:
                    x, slots = states[layer]
                    if not len(slots):
                        continue
                    references = {row: half_edit(halves, row, layer, slots, x) for row in halves}
                    meter.add_batch(layer, x, student(x, layer), rd.teacher_readout(targets, layer, slots, dev), random_dirs[layer], references)
    finally:
        capture.close()
    report = {"split": split, "rows": len(rows), "trained_batches": ctx.trained, "config": ctx.config, **meter.report()}
    rm.print_table(report)
    path = RESULTS / f"s1_readout_offline_{split}{SUFFIX}.json"
    path.write_text(json.dumps(report, indent=2))
    print("wrote", path, flush=True)


# ------------------------------------------------------------------ behaviour (generation)
def behave():
    ctx = setup(None, load_weights=True)
    old.evaluate_student(rd.LegacyView(ctx.student), f"s1readout{SUFFIX}", ctx.model, ctx.tok, ctx.layout, ctx.targets)


def smoke(config):
    """Real teacher targets and real captured states, one tiny batch: shapes, parameter counts, loss, backward, hook equivalence."""
    ctx = setup(config)
    student, targets, dev = ctx.student, ctx.targets, ctx.dev
    print("parameters by component:", rd.parameter_counts(student), flush=True)
    capture = base.Capture(ctx.model, ctx.layout, ctx.usable)
    rows = base.load_train_rows()[:6]
    states = capture.run(rows, anatomy(ctx.tok, rows), base.encode(ctx.tok, rows, dev))
    capture.close()
    for layer in (0, 17, 35):
        x, slots = states[layer]
        w_t, beta_t = rd.teacher_readout(targets, layer, slots, dev)
        loss, info = rd.distill_loss(student, x, layer, w_t, beta_t)
        loss.backward()
        w, beta0 = student(x, layer)
        d, centre, t01, t99 = rd.LegacyView(student)(x, torch.full((len(x),), layer))
        ell = rd.humor_coordinate(x, w, beta0)
        direct = x - ((ell - 1.0) / rd.squared_norm(w)).unsqueeze(-1) * w                  # logit-form edit at l* = +1
        z = ((x - centre) * d).sum(-1)
        hook = x - (z - t99).unsqueeze(-1) * d                                                # what the StudentWall hook computes
        print(f"layer {layer}: tokens {len(x)} w {tuple(w.shape)} beta0 {tuple(beta0.shape)} loss {float(loss):.3f} {info} "
              f"hook==logit-form {bool(torch.allclose(direct, hook, atol=1e-3 * float(x.abs().max())))}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "train", "offline", "behave"), required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--tag", default="", help="suffix for checkpoint / result files")
    parser.add_argument("--hidden", type=int, default=rd.HID, help="trunk width")
    parser.add_argument("--depth", type=int, default=rd.DEPTH, help="number of trunk hidden layers")
    parser.add_argument("--beta-hidden", type=int, default=rd.BETA_HID, help="hidden width of the beta0 head")
    parser.add_argument("--max-tokens", type=int, default=0, help="per layer per batch cap on tokens; 0 = every slotted usable token")
    args = parser.parse_args()
    SUFFIX = f"_{args.tag}" if args.tag else ""
    CHECKPOINT = mt.ART / f"s1_readout{SUFFIX}.pt"
    config = {"hidden": args.hidden, "beta_hidden": args.beta_hidden, "depth": args.depth}
    cap = args.max_tokens or None
    {"smoke": lambda: smoke(config), "train": lambda: train(config, args.steps, cap), "offline": lambda: offline(args.split, cap),
     "behave": behave}[args.stage]()
