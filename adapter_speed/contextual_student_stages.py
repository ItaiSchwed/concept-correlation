"""Streaming train/evaluate stages for Step 9's contextual student."""
import json
import random
from pathlib import Path

import numpy as np
import torch

import contextual_student as cs
import contextual_teacher as ct
import multitask_erase as mt
from multitask_prompts import anatomy, chat_text

FIT = mt.FIT / "fit_prompts.jsonl"
CHECKPOINT = mt.ART / "contextual_student_{variant}.pt"
RUNS = ct.RUNS
LAYERS = list(range(cs.N_LAYERS))
BATCH_SIZE = 6
MAX_TOKENS = 256



def load_fit_rows():
    rows = [json.loads(line) for line in open(FIT)]
    rows = [r for r in rows if str(r["template_id"]) != cs.HELD_OUT_TEMPLATE]
    random.Random(0).shuffle(rows)
    return rows


def training_batches(rows, tok, spans, model):
    order = sorted(range(len(rows)), key=lambda i: spans[i][0])
    for start in range(0, len(order), BATCH_SIZE):
        ids = order[start:start + BATCH_SIZE]
        batch = [rows[i] for i in ids]
        enc = tok([chat_text(tok, r["prompt"]) for r in batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(next(model.parameters()).device)
        yield batch, [spans[i] for i in ids], enc


def train(variant, steps=None):
    mt.seed_all()
    blob, teacher = cs.load_teacher()
    dictionary = cs.init_dictionary(teacher)
    model, tok = mt.load_model("left", mt.FP32)
    layout = mt.load_layout(blob)
    dev = model.device
    rows = load_fit_rows()
    spans = anatomy(tok, rows)
    slotter, captured, handles = mt.RegionSlotter(layout, strict=False), {}, []
    selected = {}
    student = cs.Student(variant, dictionary).to(dev)
    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-4, weight_decay=1e-4)
    path = Path(str(CHECKPOINT).format(variant=variant))
    done = 0
    if path.exists():
        saved = torch.load(path, map_location=dev, weights_only=False)
        student.load_state_dict(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        done = saved["batches"]
        print(f"resume {variant}: batch {done}", flush=True)
    for layer in LAYERS:
        def hook(module, args, output, layer=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            rows_idx, cols_idx, slots_idx, ends_idx = selected[layer]
            captured[layer] = (hidden[rows_idx, cols_idx].detach().cpu(), slots_idx.cpu(), ends_idx.cpu())
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    try:
        for batch_no, (batch, batch_spans, enc) in enumerate(training_batches(rows, tok, spans, model)):
            if batch_no < done:
                continue
            mask = enc["attention_mask"].bool()
            slotter.set_batch(batch, batch_spans, dev)
            rr, cc = mask.nonzero(as_tuple=True)
            slots_all = slotter(mask)[rr, cc]
            ends_all = mask.long().sum(1, keepdim=True) - 1 - (mask.long().cumsum(1) - 1).clamp(min=0)
            ends_all = ends_all[rr, cc]
            for layer in LAYERS:
                slots_cpu = slots_all.cpu()
                keep = (slots_all != layout.null) & teacher[layer]["usable"][slots_cpu.clamp(max=teacher[layer]["usable"].numel()-1)].to(dev)
                idx = keep.nonzero().flatten()
                if len(idx) > MAX_TOKENS:
                    idx = idx[torch.randperm(len(idx), device=idx.device)[:MAX_TOKENS]]
                selected[layer] = (rr[idx], cc[idx], slots_all[idx], ends_all[idx])
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            losses = []
            optimizer.zero_grad(set_to_none=True)
            for layer in LAYERS:
                x_cpu, slots_cpu, end_cpu = captured[layer]
                x, slots, from_end = x_cpu.to(dev).float(), slots_cpu.to(dev), end_cpu.to(dev)
                if not len(slots):
                    continue
                target = tuple(teacher[layer][key][slots.cpu()].to(dev) for key in ("direction", "center", "t01", "t99"))
                loss, _ = cs.distill_loss(student, x, torch.full_like(slots, layer), target, from_end)
                losses.append(loss)
            if losses:
                total = torch.stack(losses).mean()
                total.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
            done = batch_no + 1
            if done % 10 == 0:
                print(f"{variant} batch={done}/{(len(rows)+BATCH_SIZE-1)//BATCH_SIZE} loss={float(total.detach()):.4f}", flush=True)
                torch.save({"student": student.state_dict(), "optimizer": optimizer.state_dict(), "batches": done,
                            "variant": variant}, path)
            if steps and done >= steps:
                break
    finally:
        for handle in handles:
            handle.remove()
    torch.save({"student": student.state_dict(), "optimizer": optimizer.state_dict(), "batches": done,
                "variant": variant}, path)
    print("saved", path, "batches", done, flush=True)


class StudentWall:
    def __init__(self, student, model, layout, usable, mode="real", target="erase"):
        self.student, self.mode, self.target = student, mode, target
        self.usable = {layer: value.to(model.device).bool() for layer, value in usable.items()}
        self.slotter = mt.RegionSlotter(layout, strict=False)
        self.mask = None
        self.handles = []
        generator = torch.Generator(device="cpu").manual_seed(9107)
        random_directions = torch.randn(cs.N_LAYERS, cs.DIM, generator=generator).to(model.device)
        self.random_dirs = torch.nn.functional.normalize(random_directions, dim=-1)

    def prepare_batch(self, mask, rows, spans):
        self.slotter.set_batch(rows, spans, mask.device)
        self.mask = mask.bool()

    def install(self, model):
        for layer in LAYERS:
            def hook(module, args, output, layer=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[1] == 1:
                    return None
                if self.mask is None:
                    raise RuntimeError("prepare_batch must run before generation")
                slot = self.slotter(self.mask)
                valid = self.usable[layer][slot.clamp(max=self.usable[layer].numel() - 1)]
                active = self.mask & (slot != self.slotter.layout.null) & valid
                row, col = active.nonzero(as_tuple=True)
                if not len(row):
                    return None
                x = hidden[row, col].float()
                from_end = self.mask.long().sum(1, keepdim=True) - 1 - (self.mask.long().cumsum(1) - 1).clamp(min=0)
                d, center, p01, p99 = self.student(x, torch.full((len(x),), layer, device=x.device), from_end[row, col])
                z = ((x - center) * d).sum(-1)
                if self.target == "identity":
                    target = z
                elif self.target == "p01":
                    target = p01
                elif self.target == "p99":
                    target = p99
                else:
                    target = torch.zeros_like(z)
                if self.mode == "control":
                    d = self.random_dirs[layer].expand_as(d)
                z = ((x - center) * d).sum(-1, keepdim=True)
                edited = x - (z - target.unsqueeze(-1)) * d
                result = hidden.clone()
                result[row, col] = edited.to(hidden.dtype)
                return (result,) + tuple(output[1:]) if isinstance(output, tuple) else result
            self.handles.append(model.model.layers[layer].register_forward_hook(hook))
        return self

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def run(variant):
    mt.seed_all()
    blob, teacher = cs.load_teacher()
    layout = mt.load_layout(blob)
    model, tok = mt.load_model("left", mt.FP32)
    saved = torch.load(str(CHECKPOINT).format(variant=variant), map_location=model.device, weights_only=False)
    student = cs.Student(variant, cs.init_dictionary(teacher)).to(model.device)
    student.load_state_dict(saved["student"])
    evaluate_student(student, variant, model, tok, layout, teacher)


def evaluate_student(student, tag, model, tok, layout, teacher):
    """Behavioural evaluation of any student with forward(x, layer_ids, from_end) -> (d, centre, t01, t99). `teacher[l]['usable']` gives the edited slots."""
    student.eval()
    rows = [r for r in ct.eval_rows() if r["task"] in ct.EVAL_TASKS]
    spans = anatomy(tok, rows)
    names = [f"student_{tag}_{name}" for name in ("erase", "random_erase", "p01", "p99", "swctl_p01", "swctl_p99")]
    def make(name):
        mode = "control" if ("ctl" in name or "random_erase" in name) else "real"
        target = "p01" if "p01" in name else "p99" if "p99" in name else "erase"
        return StudentWall(student, model, layout, {l: teacher[l]["usable"] for l in LAYERS}, mode, target).install(model)
    def generated(name):
        adapter = make(name)
        try:
            replies = mt.generate_rows(model, tok, rows, spans, adapter)
        finally:
            adapter.remove()
        by_task = {}
        from score import score
        for r in rows:
            by_task.setdefault(r["task"], []).append({**replies[r["id"]], "template_id": r["template_id"], "score": score(r, replies[r["id"]]["reply"])})
        ct.RUNS.mkdir(parents=True, exist_ok=True)
        from text_utils import write_json
        write_json(ct.RUNS / f"{name}.json", by_task)
        breakdown = {t: {template: round(np.mean([x["score"]["correct"] for x in v if str(x["template_id"]) == template]), 3)
                         for template in sorted({str(x["template_id"]) for x in v})}
                     for t, v in by_task.items()}
        print(name, breakdown, flush=True)
    for name in names:
        if not (ct.RUNS / f"{name}.json").exists():
            generated(name)
    # Identity generation is checked on a short fixed set and must be exact.
    short_rows = rows[:8]
    short_spans = spans[:8]
    raw = mt.generate_rows(model, tok, short_rows, short_spans)
    identity = StudentWall(student, model, layout, {l: teacher[l]["usable"] for l in LAYERS}, target="identity").install(model)
    try:
        same = mt.generate_rows(model, tok, short_rows, short_spans, identity)
    finally:
        identity.remove()
    n_same = sum(raw[r["id"]]["reply"] == same[r["id"]]["reply"] for r in short_rows)
    print("identity", n_same, "/", len(short_rows), flush=True)
    if n_same != len(short_rows):
        raise RuntimeError("student identity hook does not reproduce raw generation")


def smoke():
    _, teacher = cs.load_teacher()
    dictionary = cs.init_dictionary(teacher)
    x = torch.randn(12, cs.DIM)
    d = torch.nn.functional.normalize(torch.randn_like(x), dim=-1)
    c = torch.randn_like(x)
    targets = (d, c, torch.randn(12), torch.randn(12))
    for variant in ("static", "state", "state_pos"):
        student = cs.Student(variant, dictionary)
        loss, metrics = cs.distill_loss(student, x, torch.arange(12) % cs.N_LAYERS, targets,
                                        torch.arange(12))
        loss.backward()
        print(variant, float(loss.detach()), metrics, flush=True)
