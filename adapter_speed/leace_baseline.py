"""Closed-form linear erasure of humor (LEACE-style): how much is achievable with straight-line maps?

No training. For a binary label, the optimal linear eraser removes ONE direction (in whitened space):
    u  = Sigma^{-1/2} cov(x, y)
    x' = x - Sigma^{1/2} (u u^T / |u|^2) Sigma^{-1/2} (x - mu)
After this, no linear classifier can beat chance on the data the eraser was fit on (up to finite-sample
noise, so we sweep a ridge term on Sigma). We then run the same fresh-probe test as eval_ae_isolation.

  venv/bin/python adapter_speed/leace_baseline.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from eval_ae_isolation import fit_probe, score  # noqa: E402
from search_smollm3_ae import load_datasets  # noqa: E402

RIDGES = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # relative to mean variance


class LinearEraser:
    """Fit on (x, y); `annotation(x)` is the one number removed, `erase(x)` is the neutral state."""

    def __init__(self, x, y, ridge):
        x = x.astype(np.float64)
        mu = x.mean(0)
        xc = x - mu
        self._fit(mu, xc.T @ xc / len(x), xc.T @ (y - y.mean()) / len(x), ridge)

    @classmethod
    def from_moments(cls, mu, cov, cross, ridge):
        """Fit from the mean, the covariance and Cov(x, y), e.g. accumulated over many tokens."""
        self = cls.__new__(cls)
        self._fit(mu, cov, cross, ridge)
        return self

    def _fit(self, mu, cov, cross, ridge):
        self.mu = mu
        cov = cov + ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 1e-12, None)
        self.sqrt = (vecs * np.sqrt(vals)) @ vecs.T
        self.inv_sqrt = (vecs / np.sqrt(vals)) @ vecs.T
        u = self.inv_sqrt @ cross
        self.unit = u / np.linalg.norm(u)

    def read_vector(self):
        """How the removed number is read off a raw state: annotation(x) = read_vector . (x - mu)."""
        return self.inv_sqrt @ self.unit

    def annotation(self, x):
        return (x.astype(np.float64) - self.mu) @ self.read_vector()

    def affine(self):
        """Erasure as one map x' = A x + b, so the fast adapter can run it inside the model."""
        removed_dir, read = self.sqrt @ self.unit, self.read_vector()
        A = np.eye(len(read)) - np.outer(removed_dir, read)
        return A.astype(np.float32), (removed_dir * (read @ self.mu)).astype(np.float32)

    def erase(self, x):
        removed = np.outer(self.annotation(x), self.sqrt @ self.unit)
        return (x - removed).astype(np.float32)


def mlp_score(x_tr, y_tr, x_te, y_te):
    mlp = make_pipeline(StandardScaler(), MLPClassifier((128,), alpha=1e-2, early_stopping=True,
                                                         max_iter=200, random_state=0))
    mlp.fit(x_tr, y_tr)
    return (float(roc_auc_score(y_te, mlp.predict_proba(x_te)[:, 1])),
            float(matthews_corrcoef(y_te, mlp.predict(x_te))))


def evaluate(x, y, ridge):
    eraser = LinearEraser(x["train"], y["train"], ridge)
    neutral = {k: eraser.erase(x[k]) for k in ("train", "test")}
    probe = fit_probe(neutral["train"], y["train"])
    auc, mcc = score(probe, neutral["test"], y["test"])
    mlp_auc, mlp_mcc = mlp_score(neutral["train"], y["train"], neutral["test"], y["test"])
    ann_auc, ann_mcc = score(fit_probe(eraser.annotation(x["train"])[:, None], y["train"]),
                             eraser.annotation(x["test"])[:, None], y["test"])
    return {"ridge": ridge, "mse_neutral": float(np.mean((neutral["test"] - x["test"]) ** 2)),
            "fresh_linear_auc": auc, "fresh_linear_mcc": mcc,
            "fresh_mlp_auc": mlp_auc, "fresh_mlp_mcc": mlp_mcc,
            "annotation_alone_auc": ann_auc, "annotation_alone_mcc": ann_mcc}


def main():
    ds = load_datasets()
    x = {k: getattr(ds, k).X.float().cpu().numpy() for k in ("train", "test")}
    y = {k: getattr(ds, k).y.cpu().numpy().astype(int) for k in ("train", "test")}
    rows = []
    for ridge in RIDGES:
        rows.append(evaluate(x, y, ridge))
        print(json.dumps(rows[-1]), flush=True)
    out = HERE / "results" / "leace_baseline.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"{'ridge':>8} {'mse':>7} {'lin_auc':>8} {'lin_mcc':>8} {'mlp_auc':>8} {'mlp_mcc':>8} {'ann_auc':>8}")
    for r in rows:
        print(f"{r['ridge']:8.0e} {r['mse_neutral']:7.4f} {r['fresh_linear_auc']:8.3f} {r['fresh_linear_mcc']:8.3f} "
              f"{r['fresh_mlp_auc']:8.3f} {r['fresh_mlp_mcc']:8.3f} {r['annotation_alone_auc']:8.3f}")


if __name__ == "__main__":
    main()
