"""S1 noise ceiling: how reproducible is the teacher's direction? Fit two independent teachers (halves A / B of the train prompts, split by input
sentence so no sentence is in both) with the SAME slot layout, then compare them.

  fit        one pass over the 27,000 train prompts (A then B, via multitask_erase.fit_maps); saves artifacts/s1_noise_half_{A,B}.pt  (resumable per half)
  analyze    CPU only: per (layer, slot) split-half cosine r, ceiling sqrt(2r/(1+r)) for the full-data teacher (Spearman-Brown), summary
  edit_miss  test states: edit miss (same metric as the students) between teacher A and teacher B, erase edit

  venv/bin/python -W ignore -u adapter_speed/s1_noise_ceiling.py --stage fit|analyze|edit_miss
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402
import multitask_erase as mt  # noqa: E402
import s1_stages as st  # noqa: E402
import s1_student as s1  # noqa: E402
from multitask_prompts import anatomy  # noqa: E402

HALF = lambda name: mt.ART / f"s1_noise_half_{name}.pt"  # noqa: E731
OUT = ct.RUNS.parent / "s1_noise_ceiling.json"
BANDS = {"L0-11": slice(0, 12), "L12-23": slice(12, 24), "L24-35": slice(24, 36)}


def split_halves(rows):
    """By input fields (the same sentence under every template goes to the same half)."""
    halves = {"A": [], "B": []}
    for r in rows:
        halves["AB"[zlib.crc32(json.dumps(r["fields"], sort_keys=True).encode()) % 2]].append(r)
    return halves


def fit():
    mt.seed_all()
    layout = mt.load_layout(torch.load(ct.MAPS, weights_only=False))
    halves = split_halves(st.load_train_rows())
    print({k: len(v) for k, v in halves.items()}, flush=True)
    model, tok = mt.load_model("left", mt.FP32)
    for name, rows in halves.items():
        if HALF(name).exists():
            print("skip half", name, flush=True)
            continue
        maps, counts = mt.fit_maps(model, tok, rows, anatomy(tok, rows), layout, ct.DENSE)
        real = {layer: {k: torch.from_numpy(v) for k, v in maps["real"][layer].items()} for layer in ct.DENSE}
        torch.save({"maps": real, "counts": counts}, HALF(name))
        print("saved half", name, flush=True)


def load_halves():
    return {name: torch.load(HALF(name), weights_only=False) for name in "AB"}


def analyze():
    halves = load_halves()
    weight = torch.load(ct.MAPS, weights_only=False)["counts"].sum(1).astype(np.float64)   # slot size ~ how often its tokens occur
    per_layer = []
    for layer in range(s1.N_LAYERS):
        a, b = halves["A"]["maps"][layer], halves["B"]["maps"][layer]
        use = ((a["strength"] > 0) & (b["strength"] > 0)).numpy()
        r = (a["direction"] * b["direction"]).sum(-1).numpy()[use].clip(0, 1)
        w = weight[use] / weight[use].sum()
        ceiling = np.sqrt(2 * r / (1 + r))
        per_layer.append({"layer": layer, "slots_used": int(use.sum()), "split_half_cosine_mean": float(r.mean()),
                          "split_half_cosine_weighted": float((w * r).sum()), "ceiling_cosine_weighted": float((w * ceiling).sum()),
                          "ceiling_cosine_p10": float(np.percentile(ceiling, 10)), "ceiling_cosine_p50": float(np.percentile(ceiling, 50))})
    summary = {"per_layer": per_layer}
    for band, sl in BANDS.items():
        rows = per_layer[sl]
        summary[band] = {k: round(float(np.mean([x[k] for x in rows])), 3)
                         for k in ("split_half_cosine_weighted", "ceiling_cosine_weighted", "ceiling_cosine_p10", "ceiling_cosine_p50")}
    summary["all_layers"] = {k: round(float(np.mean([x[k] for x in per_layer])), 3)
                             for k in ("split_half_cosine_weighted", "ceiling_cosine_weighted", "ceiling_cosine_p10", "ceiling_cosine_p50")}
    OUT.write_text(json.dumps({**json.loads(OUT.read_text()), "analyze": summary} if OUT.exists() else {"analyze": summary}, indent=2))
    for band in (*BANDS, "all_layers"):
        print(band, summary[band], flush=True)
    print("students on test (S1 offline): m1 cos 0.516, m2 cos 0.431, m0 cos 0.228", flush=True)


def edit_miss():
    mt.seed_all()
    halves = load_halves()
    blob = torch.load(ct.MAPS, weights_only=False)
    model, tok = mt.load_model("left", mt.FP32)
    dev = model.device
    maps = {n: {l: halves[n]["maps"][l] for l in range(s1.N_LAYERS)} for n in "AB"}
    usable = {l: ((maps["A"][l]["strength"] > 0) & (maps["B"][l]["strength"] > 0)).to(dev) for l in range(s1.N_LAYERS)}
    rows = ct.eval_rows()
    spans = anatomy(tok, rows)
    capture = st.Capture(model, mt.load_layout(blob), usable)
    miss, cos = np.zeros((s1.N_LAYERS, 2)), np.zeros((s1.N_LAYERS, 2))
    try:
        with torch.no_grad():
            for ids in st.make_batches(spans):
                batch, batch_spans = [rows[i] for i in ids], [spans[i] for i in ids]
                states = capture.run(batch, batch_spans, st.encode(tok, batch, dev))
                for layer in range(s1.N_LAYERS):
                    x, slots = states[layer]
                    if not len(slots):
                        continue
                    s = slots.cpu()
                    d = {n: maps[n][layer]["direction"][s].to(dev) for n in "AB"}
                    p = {n: (maps[n][layer]["center"][s].to(dev) * d[n]).sum(-1) for n in "AB"}
                    num, den = s1.edit_terms(x, d["A"], p["A"], d["B"], p["B"])
                    miss[layer] += (float(num), float(den))
                    cos[layer] += (float((d["A"] * d["B"]).sum(-1).sum()), len(x))
    finally:
        capture.close()
    ratio = miss[:, 0] / np.maximum(miss[:, 1], 1e-9)
    result = {"erase_edit_miss_A_vs_B_mean": round(float(ratio.mean()), 3),
              "by_band": {b: round(float(ratio[sl].mean()), 3) for b, sl in BANDS.items()},
              "token_weighted_cosine_A_vs_B": round(float(cos[:, 0].sum() / cos[:, 1].sum()), 3), "test_prompts": len(rows)}
    OUT.write_text(json.dumps({**json.loads(OUT.read_text()), "edit_miss": result} if OUT.exists() else {"edit_miss": result}, indent=2))
    print(result, flush=True)
    print("students on test (S1 offline, erase miss): m1 0.781, m2 0.824, m0 0.962", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("fit", "analyze", "edit_miss"), required=True)
    {"fit": fit, "analyze": analyze, "edit_miss": edit_miss}[parser.parse_args().stage]()
