"""Why did strict per-index L35 give MCC .39 while the earlier last-token L35 eraser gave .01?
Edit the LAST token only, end-aligned (old keying), with each estimator:
  mean: rank-one class-mean projection (new estimator)
  ols:  regress out the covariance-weighted score (LEACE-like, old estimator)
Result (n=953): mean MCC -0.114, ols MCC 0.094, vs index-keyed strict L35 MCC 0.390 -> keying is the cause.
"""
import sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import matthews_corrcoef
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from erase_clean import FP32
from erase_sweep import load_model
from train_smollm3 import format_prompt, load_data_rows, seed_all
from switch_test import answer_token_ids
import layer_token_eraser as lte

LAYER, N_FIT = 35, 3000
seed_all()
model, tok = load_model("left", FP32)
rows = load_data_rows()
selected, _, max_pos, _ = lte.select_splits(tok, rows)
test = selected["test"]

def batches(sentences, bs=16):
    for s in range(0, len(sentences), bs):
        enc = tok([format_prompt(tok, x) for x in sentences[s:s+bs]], return_tensors="pt", padding=True).to(model.device)
        yield s, enc, (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)

# capture last-token states at LAYER on a train subset (end-aligned)
store = {}
h = model.model.layers[LAYER].register_forward_hook(lambda m, a, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
idx = np.random.default_rng(0).choice(len(selected["train"]["labels"]), N_FIT, replace=False)
sent = [selected["train"]["sentences"][i] for i in idx]; y = selected["train"]["labels"][idx]
X = []
for s, enc, pos in batches(sent):
    with torch.inference_mode(): model(**enc, position_ids=pos, use_cache=False)
    X.append(store["h"][:, -1].float().cpu().numpy())
X = np.concatenate(X).astype(np.float64); h.remove()
mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
center = (mu1 + mu0) / 2
d = mu1 - mu0; d /= np.linalg.norm(d)
Xc = X - X.mean(0)
w = np.linalg.solve(np.cov(Xc.T) + 1e-3 * np.trace(np.cov(Xc.T)) / X.shape[1] * np.eye(X.shape[1]), mu1 - mu0)  # LDA/OLS direction

tid = answer_token_ids(tok)
def run(edit):
    hk = model.model.layers[LAYER].register_forward_hook(edit); sc = []
    for s, enc, pos in batches(test["sentences"]):
        edit.mask = enc["attention_mask"].bool()
        with torch.inference_mode():
            lg = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        sc += (lg[:, tid[0]] - lg[:, tid[1]]).cpu().tolist()
    hk.remove(); p = (np.array(sc) > 0).astype(int)
    return matthews_corrcoef(test["labels"], p), p[test["labels"] == 0].mean()

dev = model.device
def make(kind):
    if kind == "mean":   # rank-one, center, direction d
        c, u = torch.tensor(center, device=dev, dtype=torch.float32), torch.tensor(d, device=dev, dtype=torch.float32)
        def f(m, a, o):
            hid = o[0] if isinstance(o, tuple) else o
            v = hid[:, -1].float(); hid[:, -1] = (v - ((v - c) @ u)[:, None] * u).to(hid.dtype)
            return (hid,) + tuple(o[1:]) if isinstance(o, tuple) else hid
    else:                # OLS/LDA score regressed out (LEACE-like)
        wv = torch.tensor(w / np.linalg.norm(w), device=dev, dtype=torch.float32)
        c = torch.tensor(center, device=dev, dtype=torch.float32)
        # remove component along the covariance-weighted direction: x <- x - (cov w)(w.x_c)/(w' cov w)
        S = torch.tensor(np.cov(Xc.T), device=dev, dtype=torch.float32)
        Sw = S @ wv; denom = wv @ Sw
        def f(m, a, o):
            hid = o[0] if isinstance(o, tuple) else o
            v = hid[:, -1].float(); hid[:, -1] = (v - ((v - c) @ wv)[:, None] * Sw[None] / denom).to(hid.dtype)
            return (hid,) + tuple(o[1:]) if isinstance(o, tuple) else hid
    f.mask = None; return f

for kind in ("mean", "ols"):
    print("A/B end-aligned last-token", kind, run(make(kind)), flush=True)
