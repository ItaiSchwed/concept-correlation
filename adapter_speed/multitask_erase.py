"""Strict position-wise erasure on the multi-task benchmark (Step 7): region slots, fit, edited generation.

Slots (one rank-one class-mean map each, per layer): item tokens keyed by (task, offset from the item end), post tokens keyed by
(task, template, offset from the prompt end). Pre-item tokens cannot depend on the item (causal attention) and get no edit.
Edits are applied to the prefill only; generated tokens are never touched. Prompts whose item or post is longer than the fitted
capacity are excluded from evaluation, never left partly edited.

  venv/bin/python -u adapter_speed/multitask_erase.py --stage pool|fit|evalset|smoke|run [--group zeroing]
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data" / "build"))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from layer_token_eraser import LAYERS, MIN_CLASS_EXAMPLES, TokenPositionAdapter  # noqa: E402
from multitask_prompts import EDITED, benchmark_rows, anatomy, build_pool, chat_text, eval_texts, render_fit  # noqa: E402
from score import score  # noqa: E402
from text_utils import read_json, write_json  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402

ART, RESULTS, FIT = HERE / "artifacts", HERE / "results", HERE / "data" / "multitask_v1_fit"
MAPS, EVAL_IDS, RUNS = ART / "multitask_maps.pt", RESULTS / "multitask_eval_ids.json", RESULTS / "multitask_runs"
CALIB = ART / "multitask_calibration.pt"
CALIB_PROMPTS = 9000
EVAL_SIZE = {"detect": 200, "compare": 200, "locate": 60, "transform": 60, "explain": 60}
FIT_BATCH, GEN_BATCH, MAX_NEW = 12, 6, 220


# ------------------------------------------------------------------ slots
class Layout:
    """Slot space: an item block per task (offsets from the item end), a post block per (task, template), one null slot."""
    def __init__(self, item_caps, post_caps):
        self.item_caps, self.post_caps = item_caps, post_caps  # {task: I}, {"task:template": P}
        self.item_base, self.post_base, total = {}, {}, 0
        for task, cap in item_caps.items():
            self.item_base[task], total = total, total + cap
        for key, cap in post_caps.items():
            self.post_base[key], total = total, total + cap
        self.null, self.n_slots = total, total + 1

    def meta(self, task, template_id):
        key = f"{task}:{template_id}"
        return self.item_base[task], self.item_caps[task], self.post_base[key], self.post_caps[key]

    def to_json(self):
        return {"item_caps": self.item_caps, "post_caps": self.post_caps}


class RegionSlotter:
    """Callable(mask) -> slot index per token; per-batch spans are set with set_batch before every forward."""
    def __init__(self, layout, strict=True):
        self.layout, self.strict = layout, strict

    def set_batch(self, rows, spans, device):
        meta = [self.layout.meta(r["task"], r["template_id"]) for r in rows]
        t = lambda values: torch.tensor(values, device=device).unsqueeze(1)  # noqa: E731
        self.start, self.end = t([s[1] for s in spans]), t([s[2] for s in spans])
        self.item_base, self.item_cap, self.post_base, self.post_cap = (t([m[i] for m in meta]) for i in range(4))

    def __call__(self, mask):
        mask = mask.bool()
        position = (mask.long().cumsum(1) - 1).clamp(min=0)
        from_end = mask.long().sum(1, keepdim=True) - 1 - position
        in_item, in_post = (position >= self.start) & (position < self.end), position >= self.end
        item_k = self.end - 1 - position
        overflow = mask & torch.where(in_item, item_k >= self.item_cap, in_post & (from_end >= self.post_cap))
        if self.strict and bool(overflow.any()):
            raise RuntimeError("prompt exceeds the fitted slot capacity; exclude it before evaluating")
        local = torch.where(in_item, self.item_base + item_k, self.post_base + from_end)
        return torch.where(mask & ~overflow & (in_item | in_post), local, torch.full_like(local, self.layout.null))


class RegionAdapter(TokenPositionAdapter):
    def prepare_batch(self, attention_mask, rows, spans):
        self.slotter.set_batch(rows, spans, attention_mask.device)
        self.prepare(attention_mask)


# ------------------------------------------------------------------ fit
def fitted_caps(rows, spans):
    """Largest item offset per task and post offset per template that still has MIN_CLASS_EXAMPLES per class."""
    item_len, post_len = defaultdict(list), defaultdict(list)
    for r, (n, s, e) in zip(rows, spans):
        item_len[r["task"]].append((e - s, r["label"]))
        post_len[f"{r['task']}:{r['template_id']}"].append((n - e, r["label"]))

    def cap(pairs):
        best = 0
        for k in range(1, max(length for length, _ in pairs) + 1):
            if all(sum(1 for length, label in pairs if length >= k and label == c) >= MIN_CLASS_EXAMPLES for c in (0, 1)):
                best = k
        return best
    return {t: cap(v) for t, v in item_len.items()}, {k: cap(v) for k, v in post_len.items()}


def batches(rows, spans, tok, size):
    order = sorted(range(len(rows)), key=lambda i: spans[i][0])
    for start in range(0, len(order), size):
        idx = order[start:start + size]
        texts = [chat_text(tok, rows[i]["prompt"]) for i in idx]
        yield idx, tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)


def fit_maps(model, tok, rows, spans, layout, layers=LAYERS):
    dim, n_cells = model.config.hidden_size, layout.n_slots * 2
    sums = {layer: torch.zeros(n_cells, dim, dtype=torch.float64) for layer in layers}
    counts = torch.zeros(n_cells, dtype=torch.long)
    slotter, captured, handles = RegionSlotter(layout, strict=False), {}, []
    for layer in layers:
        def hook(module, args, output, layer=layer):
            captured[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    try:
        for done, (idx, enc) in enumerate(batches(rows, spans, tok, FIT_BATCH)):
            enc = enc.to(model.device)
            mask = enc["attention_mask"].bool()
            slotter.set_batch([rows[i] for i in idx], [spans[i] for i in idx], model.device)
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            r, c = mask.nonzero(as_tuple=True)
            slot = slotter(mask)[r, c]
            label = torch.tensor([rows[i]["label"] for i in idx], device=mask.device)[r]
            keep = slot != layout.null
            cell = (slot * 2 + label)[keep].cpu()
            counts += torch.bincount(cell, minlength=n_cells)
            for layer in layers:
                sums[layer].index_add_(0, cell, captured[layer][r, c][keep].float().cpu().double())
            if done % 100 == 0:
                print(f"fit {done * FIT_BATCH}/{len(rows)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    counts = counts.view(-1, 2).numpy()
    maps = {"real": {}, "control": {}}
    supported = counts.min(1) >= MIN_CLASS_EXAMPLES
    supported[layout.null] = False
    for layer in layers:
        mean = (sums[layer].view(-1, 2, dim) / torch.from_numpy(np.maximum(counts, 1))[:, :, None].double()).numpy()
        center = ((counts[:, :, None] * mean).sum(1) / np.maximum(counts.sum(1, keepdims=True), 1)).astype(np.float32)
        diff = (mean[:, 1] - mean[:, 0]).astype(np.float32)
        norm = np.linalg.norm(diff, axis=1, keepdims=True)
        usable = supported & (norm[:, 0] > 1e-10)
        direction = np.where(usable[:, None], diff / np.maximum(norm, 1e-10), 0).astype(np.float32)
        rng = np.random.default_rng(401 + layer)
        rand = rng.normal(size=direction.shape).astype(np.float32)
        rand = np.where(usable[:, None], rand / np.linalg.norm(rand, axis=1, keepdims=True), 0).astype(np.float32)
        strength = usable.astype(np.float32)
        maps["real"][layer] = {"center": center, "direction": direction, "strength": strength}
        maps["control"][layer] = {"center": center, "direction": rand, "strength": strength.copy()}
    return maps, counts


# ------------------------------------------------------------------ generation under edits
def make_adapter(maps, layout, layers, kind, model, target_p=None, calibration=None):
    """kind: real or control directions. target_p: None = erase (coordinate 0); else set the coordinate to the value whose calibrated P(funny) is target_p
    (the numeric target comes from the REAL calibration, also for the control: same size of edit)."""
    entries = {}
    for layer in layers:
        entry = dict(maps[kind][layer])
        if target_p is not None:
            a, b = calibration[layer]["a"], calibration[layer]["b"]
            usable = (a > 1e-3) & (maps["real"][layer]["strength"] > 0)
            entry["target"] = np.where(usable, (np.log(target_p / (1 - target_p)) - b) / np.where(usable, a, 1), 0).astype(np.float32)
            entry["strength"] = usable.astype(np.float32)
        entries[layer] = entry
    return RegionAdapter(entries, layers, RegionSlotter(layout)).install(model, only_prefill=True)


def generate_rows(model, tok, rows, spans, adapter=None):
    out = {}
    for start in range(0, len(rows), GEN_BATCH):
        batch = rows[start:start + GEN_BATCH]
        enc = tok([chat_text(tok, r["prompt"]) for r in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        if adapter is not None:
            adapter.prepare_batch(enc["attention_mask"], batch, spans[start:start + GEN_BATCH])
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, o in zip(batch, gen):
            new = o[enc["input_ids"].shape[1]:]
            out[r["id"]] = {"id": r["id"], "reply": tok.decode(new, skip_special_tokens=True), "new_tokens": int((new != tok.pad_token_id).sum())}
    return out


# ------------------------------------------------------------------ stages
def load_layout(blob):
    return Layout(blob["layout"]["item_caps"], blob["layout"]["post_caps"])


def stage_pool(per_template):
    rows = benchmark_rows()
    pool = build_pool(set(eval_texts(rows)))
    fit_rows = render_fit(pool, per_template)
    FIT.mkdir(parents=True, exist_ok=True)
    with open(FIT / "fit_prompts.jsonl", "w") as handle:
        for r in fit_rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(fit_rows), "fit prompts;", {k: dict(Counter(s for _, s in v)) for k, v in pool.items()})


def stage_fit(limit, layers=LAYERS, path=MAPS):
    seed_all()
    rows = [json.loads(line) for line in open(FIT / "fit_prompts.jsonl")]
    random.Random(0).shuffle(rows)
    rows = rows[:limit]
    model, tok = load_model("left", FP32)
    spans = anatomy(tok, rows)
    item_caps, post_caps = fitted_caps(rows, spans)
    layout = Layout(item_caps, post_caps)
    print("item caps", item_caps, "| post caps", post_caps, "| slots", layout.n_slots, flush=True)
    maps, counts = fit_maps(model, tok, rows, spans, layout, layers)
    ART.mkdir(exist_ok=True)
    torch.save({"layout": layout.to_json(), "maps": maps, "counts": counts, "layers": list(layers), "n_fit": len(rows)}, path)
    print("saved", path)


def stage_calibrate(layers=LAYERS, maps_path=MAPS, calib_path=CALIB):
    """Per (layer, slot): P(funny) = sigmoid(a z + b) from the unedited projections z = (x - c) . d of a fit subsample."""
    from sklearn.linear_model import LogisticRegression
    seed_all()
    blob = torch.load(maps_path, weights_only=False)
    layout, maps = load_layout(blob), blob["maps"]
    rows = [json.loads(line) for line in open(FIT / "fit_prompts.jsonl")]
    random.Random(1).shuffle(rows)
    rows = rows[:CALIB_PROMPTS]
    model, tok = load_model("left", FP32)
    spans = anatomy(tok, rows)
    slotter, captured, handles = RegionSlotter(layout, strict=False), {}, []
    for layer in layers:
        def hook(module, args, output, layer=layer):
            captured[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    store = {layer: {"slot": [], "z": [], "label": []} for layer in layers}
    dev = {layer: {k: torch.as_tensor(v, device=model.device) for k, v in maps["real"][layer].items()} for layer in layers}
    try:
        for done, (idx, enc) in enumerate(batches(rows, spans, tok, FIT_BATCH)):
            enc = enc.to(model.device)
            mask = enc["attention_mask"].bool()
            slotter.set_batch([rows[i] for i in idx], [spans[i] for i in idx], model.device)
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            r, c = mask.nonzero(as_tuple=True)
            slot = slotter(mask)[r, c]
            label = torch.tensor([rows[i]["label"] for i in idx], device=mask.device)[r]
            keep = (slot != layout.null)
            for layer in layers:
                m = dev[layer]
                x = captured[layer][r, c][keep].float()
                z = ((x - m["center"][slot[keep]]) * m["direction"][slot[keep]]).sum(-1)
                store[layer]["slot"].append(slot[keep].cpu()); store[layer]["z"].append(z.cpu()); store[layer]["label"].append(label[keep].cpu())
            if done % 100 == 0:
                print(f"calibrate {done * FIT_BATCH}/{len(rows)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    out = {}
    for layer in layers:
        slot, z, label = (torch.cat(store[layer][k]).numpy() for k in ("slot", "z", "label"))
        a, b = np.zeros(layout.n_slots, np.float32), np.zeros(layout.n_slots, np.float32)
        order = np.argsort(slot, kind="stable")
        slot, z, label = slot[order], z[order], label[order]
        bounds = np.searchsorted(slot, np.arange(layout.n_slots + 1))
        for k in range(layout.n_slots):
            zz, yy = z[bounds[k]:bounds[k + 1]], label[bounds[k]:bounds[k + 1]]
            if maps["real"][layer]["strength"][k] > 0 and len(set(yy.tolist())) == 2:
                fit = LogisticRegression(class_weight="balanced", C=1e3).fit(zz[:, None], yy)
                a[k], b[k] = fit.coef_[0, 0], fit.intercept_[0]
        out[layer] = {"a": a, "b": b}
        print(f"calibrated L{layer}: median a {np.median(a[a != 0]):.3f}, share a<=0: {np.mean(a[maps['real'][layer]['strength'] > 0] <= 1e-3):.3f}", flush=True)
    torch.save(out, calib_path)


def stage_evalset(seed=3):
    rows, rng = benchmark_rows(), random.Random(seed)
    tok = __import__("multitask_prompts").load_tokenizer()
    layout = load_layout(torch.load(MAPS, weights_only=False))
    spans = dict(zip((r["id"] for r in rows), anatomy(tok, rows)))
    ids, report = {}, {}
    for task in EDITED:
        pool = [r for r in rows if r["task"] == task and not (task == "explain" and r["inputs"].get("scene"))]
        fits = [r for r in pool if spans[r["id"]][2] - spans[r["id"]][1] <= layout.item_caps[task]
                and spans[r["id"]][0] - spans[r["id"]][2] <= layout.post_caps[f"{task}:{r['template_id']}"]]
        by_source = defaultdict(list)
        for r in fits:
            by_source[r["meta"]["source"]].append(r["id"])
        take = []
        for group in by_source.values():
            take += rng.sample(group, min(len(group), round(EVAL_SIZE[task] * len(group) / len(fits))))
        take += rng.sample([r["id"] for r in fits if r["id"] not in take], max(0, EVAL_SIZE[task] - len(take)))
        take = take[:EVAL_SIZE[task]]
        rng.shuffle(take)  # any prefix of the list is then a fair sample (the Luna judging is done in stages)
        ids[task] = take
        report[task] = {"eligible": len(fits), "of": len(pool), "by_source": {s: len(v) for s, v in by_source.items()}}
    write_json(EVAL_IDS, ids)
    print(json.dumps(report))


def condition_list(group):
    layers = LAYERS
    if group == "zeroing":
        names = [f"erase:L{l}" for l in layers] + [f"erase:L35-L{l}" for l in layers[1:]]
        return ["raw"] + names + [f"ctl:L{l}" for l in layers] + ["ctl:L35-L20", "ctl:L35-L5"]
    if group == "switch":
        return [f"{kind}:L{l}:p{p}" for kind in ("switch", "swctl") for l in layers for p in ("01", "99")]
    raise ValueError(group)


def condition_spec(name):
    """(layers, kind, target_p) of a condition name: erase:L25, erase:L35-L20, ctl:L25, switch:L25:p99, swctl:L25:p01."""
    head, body = name.split(":")[0], name.split(":")[1]
    kind = "control" if head in ("ctl", "swctl") else "real"
    target = {"p01": 0.01, "p99": 0.99}[name.split(":")[2]] if head in ("switch", "swctl") else None
    return condition_layers(name), kind, target


def condition_layers(name):
    body = name.split(":")[1]
    if "-" in body:
        low = int(body.split("-L")[1])
        return [l for l in LAYERS if l >= low]
    return [int(body[1:])]


def eval_rows():
    ids, rows = read_json(EVAL_IDS), {r["id"]: r for r in benchmark_rows()}
    return [rows[i] for task in EDITED for i in ids[task]]


def stage_smoke():
    """Identity edit must reproduce raw generation exactly; a real L25 erase must change it."""
    seed_all()
    blob = torch.load(MAPS, weights_only=False)
    layout, maps = load_layout(blob), blob["maps"]
    model, tok = load_model("left", FP32)
    rows = eval_rows()[::97][:6] + eval_rows()[-6:]
    spans = anatomy(tok, rows)
    raw = generate_rows(model, tok, rows, spans)
    ident = {k: {l: {**v, "strength": np.zeros_like(v["strength"])} for l, v in maps[k].items()} for k in maps}
    adapter = make_adapter(ident, layout, [25], "real", model)
    same = generate_rows(model, tok, rows, spans, adapter)
    adapter.remove()
    adapter = make_adapter(maps, layout, [25], "real", model)
    edited = generate_rows(model, tok, rows, spans, adapter)
    adapter.remove()
    n_same, n_diff = sum(raw[i]["reply"] == same[i]["reply"] for i in raw), sum(raw[i]["reply"] != edited[i]["reply"] for i in raw)
    print("identity edit equals raw:", n_same, "/", len(raw))
    print("L25 erase differs from raw:", n_diff, "/", len(raw))
    adapter = make_adapter(maps, layout, LAYERS, "real", model)
    wall = generate_rows(model, tok, rows, spans, adapter)
    adapter.remove()
    n_wall = sum(raw[i]["reply"] != wall[i]["reply"] for i in raw)
    print("wall L35-L5 differs from raw:", n_wall, "/", len(raw))
    if n_same != len(raw) or n_wall == 0:
        raise SystemExit("SMOKE FAILED: identity edit must reproduce raw exactly and the wall must change something")
    for r in rows[:3]:
        print(r["task"], "| raw:", raw[r["id"]]["reply"][:110].replace("\n", " "), "| erased:", edited[r["id"]]["reply"][:110].replace("\n", " "))


def stage_run(group):
    seed_all()
    blob = torch.load(MAPS, weights_only=False)
    layout, maps = load_layout(blob), blob["maps"]
    calibration = torch.load(CALIB, weights_only=False) if group == "switch" else None
    model, tok = load_model("left", FP32)
    rows = eval_rows()
    spans = anatomy(tok, rows)
    RUNS.mkdir(parents=True, exist_ok=True)
    for name in condition_list(group):
        path = RUNS / f"{name.replace(':', '_')}.json"
        if path.exists():
            continue
        adapter = None
        if name != "raw":
            layers, kind, target = condition_spec(name)
            adapter = make_adapter(maps, layout, layers, kind, model, target, calibration)
        replies = generate_rows(model, tok, rows, spans, adapter)
        if adapter is not None:
            adapter.remove()
        by_task = defaultdict(list)
        for r in rows:
            by_task[r["task"]].append({**replies[r["id"]], "score": score(r, replies[r["id"]]["reply"])})
        write_json(path, by_task)
        print(name, {t: round(sum(x["score"]["correct"] for x in v) / len(v), 3) for t, v in by_task.items() if t in ("detect", "compare")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("pool", "fit", "calibrate", "evalset", "smoke", "run"), required=True)
    parser.add_argument("--group", default="zeroing")
    parser.add_argument("--per-template", type=int, default=600)
    parser.add_argument("--limit", type=int, default=10 ** 9)
    args = parser.parse_args()
    {"pool": lambda: stage_pool(args.per_template), "fit": lambda: stage_fit(args.limit), "evalset": stage_evalset,
     "smoke": stage_smoke, "run": lambda: stage_run(args.group), "calibrate": stage_calibrate}[args.stage]()
