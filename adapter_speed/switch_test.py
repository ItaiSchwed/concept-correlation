"""Step 2 of TASKS.md: the switch. Set the funniness number to the funny or the not-funny level and see if the answer follows.

Every eraser is rank one: x' = x - M (x - mu) with M = sigma * u v^T (u unit: where it writes, v unit: what it reads).
Replacing the read coordinate v.x by a target tau instead of its pooled mean gives a dial:
    x' = x - sigma * u * (v.x - tau)        tau = not-funny level -> "off", funny level -> "on", pooled mean -> erase
Levels are the class means of v.x over training states. The readout is the model's score for the first answer
token ("Hum" minus "Not") from one forward pass, so no generation is involved (task 2.1).
Control: write the SAME amount into a random direction instead (x' = x - sigma * d * (v.x - tau)), so any effect of
the edit's size alone shows up.

  venv/bin/python -u adapter_speed/switch_test.py --stage check|run|report --erasers v1|v2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import matthews_corrcoef

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32  # noqa: E402
from erase_refit import load_layer  # noqa: E402
from erase_sweep import SWEEP_DIR, load_model  # noqa: E402
from fast_adapter import AllPositionsAdapter, FusedAdapter  # noqa: E402
from train_smollm3 import DEVICE, format_prompt, load_data_rows, seed_all  # noqa: E402

RESULTS = HERE / "results"
OUT = RESULTS / "switch_test.json"
BATCH = 16
LAST_ONLY_LAYERS, ALL_POSITION_LAYERS = [35, 30, 25, 20], [20, 15]
DOSES = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]  # 0 = not-funny level, 1 = funny level


# ------------------------------------------------------------------ maps
class RankOne:
    """One position kind's eraser decomposed as M = sigma u v^T, with the class levels of v.x."""

    def __init__(self, A, b, funny_states, plain_states, seed):
        M = np.eye(len(A)) - A.astype(np.float64)
        matrix_norm = float(np.linalg.norm(M))
        if matrix_norm <= 1e-12:
            # Some positions have no fitted edit. Their set-value intervention is a no-op.
            self.u = np.zeros(len(A), dtype=np.float64)
            self.v = np.zeros(len(A), dtype=np.float64)
            self.sigma = 0.0
            self.rank_one_residual = 0.0
            self.pooled = self.funny = self.plain = 0.0
        else:
            j = int(np.argmax(np.linalg.norm(M, axis=0)))
            self.u = M[:, j] / np.linalg.norm(M[:, j])
            sv = M.T @ self.u
            self.sigma = float(np.linalg.norm(sv))
            if self.sigma <= 1e-12:
                raise ValueError("nonzero eraser matrix produced a zero rank-one scale")
            self.v = sv / self.sigma
            self.rank_one_residual = float(np.linalg.norm(M - self.sigma * np.outer(self.u, self.v)) / matrix_norm)
            self.pooled = float(self.u @ b.astype(np.float64) / self.sigma)  # v.mu: the level the eraser sets
            self.funny = float((funny_states.astype(np.float64) @ self.v).mean())
            self.plain = float((plain_states.astype(np.float64) @ self.v).mean())
        d = np.random.default_rng(seed).normal(size=len(self.u))
        self.rand = d / np.linalg.norm(d)

    def level(self, dose):
        return self.plain + dose * (self.funny - self.plain)

    def affine(self, tau, random_write=False):
        w = self.rand if random_write else self.u
        return (np.eye(len(w)) - self.sigma * np.outer(w, self.v)).astype(np.float32), (self.sigma * tau * w).astype(np.float32)


def build_rank_one(maps, layer):
    data = load_layer(layer)
    funny, plain = data["y"]["train"] == 1, data["y"]["train"] == 0
    tfunny, tplain = data["token_y"]["train"] == 1, data["token_y"]["train"] == 0
    out = {}
    for k in range(1, data["suffix_len"] + 1):
        x = data["suffix"]["train"][:, k - 1]
        out[f"suffix_{k}"] = RankOne(*maps["layers"][layer][f"suffix_{k}"]["real"], x[funny], x[plain], seed=k)
    t = data["tokens"]["train"]
    out["body"] = RankOne(*maps["layers"][layer]["body"]["real"], t[tfunny], t[tplain], seed=99)
    return out


def adapter_for(parts, positions, dose, random_write, prefix_len, suffix_len):
    """dose=None sets the pooled level (plain erasure)."""
    tau = lambda r: r.pooled if dose is None else r.level(dose)
    if positions == "last":
        return FusedAdapter.from_affine(*parts["suffix_1"].affine(tau(parts["suffix_1"]), random_write))
    tails = [parts[f"suffix_{k}"].affine(tau(parts[f"suffix_{k}"]), random_write) for k in range(1, suffix_len + 1)]
    return AllPositionsAdapter(tails, parts["body"].affine(tau(parts["body"]), random_write), prefix_len)


# --------------------------------------------------------------- readout
def answer_token_ids(tok):
    return tok.encode("Humorous", add_special_tokens=False)[0], tok.encode("Not", add_special_tokens=False)[0]


def readout(model, tok, sentences, adapter=None, layer=None):
    """Model score for 'Humorous' minus 'Not' at the first answer token, one forward pass, prefill only."""
    ids = answer_token_ids(tok)
    if adapter is not None:
        adapter.install(model, only_prefill=True, layer=layer)
    out = []
    for start in range(0, len(sentences), BATCH):
        prompts = [format_prompt(tok, s) for s in sentences[start:start + BATCH]]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        if adapter is not None:
            adapter.prepare(enc["attention_mask"])
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        out.append((logits[:, ids[0]] - logits[:, ids[1]]).cpu().numpy())
    if adapter is not None:
        adapter.handle.remove()
    return np.concatenate(out)


def summarize(scores, y):
    pred = (scores > 0).astype(int)
    return {"p_humorous_given_funny": float(pred[y == 1].mean()), "p_humorous_given_plain": float(pred[y == 0].mean()),
            "mean_score_funny": float(scores[y == 1].mean()), "mean_score_plain": float(scores[y == 0].mean()),
            "accuracy": float((pred == y).mean()), "mcc": float(matthews_corrcoef(y, pred))}


# ------------------------------------------------------------------ stages
def test_sentences(limit=None):
    rows = load_data_rows()["test"].iloc[:limit]
    return rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int)


def stage_check(model, tok):
    """Task 2.1: the readout's sign should match the first word the raw model generates."""
    sents, y = test_sentences()
    scores = readout(model, tok, sents)
    gen = json.loads((RESULTS / "erase_clean_responses.json").read_text())["raw"]
    said_humorous = np.array([r.strip().lower().startswith("hum") for r in gen[:len(sents)]])
    agree = float(((scores > 0) == said_humorous).mean())
    res = {"agreement_with_generated_first_word": agree, "raw_readout": summarize(scores, y)}
    print("readout vs generated first word agreement:", round(agree, 4), "| raw readout:", res["raw_readout"], flush=True)
    return res


def stage_run(model, tok, maps, layers_last, layers_all, doses):
    sents, y = test_sentences()
    prefix_len, suffix_len = maps["prefix_len"], maps["suffix_len"]
    results = {"raw": summarize(readout(model, tok, sents), y)}
    print("raw", results["raw"], flush=True)
    plan = [(l, "last") for l in layers_last] + [(l, "all") for l in layers_all]
    for layer, positions in plan:
        parts = build_rank_one(maps, layer)
        gap = {"funny_level": parts["suffix_1"].funny, "plain_level": parts["suffix_1"].plain,
               "pooled_level": parts["suffix_1"].pooled, "rank_one_residual": parts["suffix_1"].rank_one_residual}
        results[f"L{layer}_{positions}_levels"] = gap
        print(f"layer {layer} {positions}: levels {gap}", flush=True)
        conditions = {"erase": (None, False), "force_plain": (0.0, False), "force_funny": (1.0, False),
                      "random_write_plain": (0.0, True), "random_write_funny": (1.0, True)}
        conditions.update({f"dose_{d:g}": (d, False) for d in doses if d not in (0.0, 1.0)})
        for name, (dose, rand) in conditions.items():
            adapter = adapter_for(parts, positions, dose, rand, prefix_len, suffix_len)
            results[f"L{layer}_{positions}_{name}"] = summarize(readout(model, tok, sents, adapter, layer), y)
            r = results[f"L{layer}_{positions}_{name}"]
            print(f"  {name:20s} P(Hum|funny) {r['p_humorous_given_funny']:.2f}  P(Hum|plain) {r['p_humorous_given_plain']:.2f}"
                  f"  MCC {r['mcc']:.2f}", flush=True)
        OUT.write_text(json.dumps({**json.loads(OUT.read_text()), **results}, indent=2))
        parts.clear()
    return results


def stage_report():
    r = json.loads(OUT.read_text())
    raw = r["raw"]
    print(f"raw: P(Hum|funny) {raw['p_humorous_given_funny']:.2f}, P(Hum|plain) {raw['p_humorous_given_plain']:.2f}, MCC {raw['mcc']:.2f}")
    print("| Layer | Positions | Edit | P(Hum given funny) | P(Hum given plain) | MCC |\n|---|---|---|---|---|---|")
    for key, v in r.items():
        if key.startswith("L") and "_levels" not in key:
            layer, positions, name = key.split("_", 2)
            print(f"| {layer[1:]} | {positions} | {name} | {v['p_humorous_given_funny']:.2f} | {v['p_humorous_given_plain']:.2f} | {v['mcc']:.2f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["check", "run", "report", "all"], default="all")
    ap.add_argument("--erasers", choices=["v1", "v2"], default="v2")
    ap.add_argument("--layers-last", type=int, nargs="*", default=LAST_ONLY_LAYERS)
    ap.add_argument("--layers-all", type=int, nargs="*", default=ALL_POSITION_LAYERS)
    args = ap.parse_args()
    if not OUT.exists():
        OUT.write_text("{}")
    if args.stage == "report":
        return stage_report()
    seed_all()
    model, tok = load_model("left", FP32)
    if args.stage in ("check", "all"):
        OUT.write_text(json.dumps({**json.loads(OUT.read_text()), "check": stage_check(model, tok)}, indent=2))
    if args.stage in ("run", "all"):
        path = SWEEP_DIR / ("clean_erasers_v2.pt" if args.erasers == "v2" else "clean_erasers.pt")
        maps = torch.load(path, weights_only=False)
        stage_run(model, tok, maps, args.layers_last, args.layers_all, DOSES)
        stage_report()


if __name__ == "__main__":
    main()
