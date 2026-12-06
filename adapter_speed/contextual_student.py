"""Step 9, stage S: a contextual eraser distilled from the dense per-template teacher (see CONTEXTUAL_ERASER.md).

Student S(x, l): token state x + layer l -> unit direction d, centre c, calibrated targets t01 / t99 (attention over a per-layer dictionary
initialised from the teacher's own maps). The edit stays rank-one and exact: x' = x - (z - z*) d. No learned decoder, no adversary.

  venv/bin/python -u adapter_speed/contextual_student.py --stage train|run --variant static|state|state_pos
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402
import multitask_erase as mt  # noqa: E402
from multitask_prompts import anatomy  # noqa: E402

HELD_OUT_TEMPLATE = "5"          # one template per edited task never seen by the student
N_LAYERS, DIM, K, DQ, DL = 36, 2048, 64, 128, 32
STUDENT = lambda variant: mt.ART / f"contextual_student_{variant}.pt"  # noqa: E731


# ------------------------------------------------------------------ teacher tensors
def load_teacher():
    blob = torch.load(ct.MAPS, weights_only=False)
    calib = torch.load(ct.CALIB, weights_only=False)
    out = {}
    for layer in range(N_LAYERS):
        real = blob["maps"]["real"][layer]
        a, b = calib[layer]["a"], calib[layer]["b"]
        usable = (real["strength"] > 0) & (a > 1e-3)
        safe = np.where(usable, a, 1.0)
        t = lambda p: np.where(usable, (math.log(p / (1 - p)) - b) / safe, 0.0).astype(np.float32)  # noqa: E731
        out[layer] = {"center": torch.from_numpy(real["center"]), "direction": torch.from_numpy(real["direction"]),
                      "usable": torch.from_numpy(usable), "t01": torch.from_numpy(t(0.01)), "t99": torch.from_numpy(t(0.99))}
    return blob, out


def spherical_kmeans(dirs, k, iters=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = dirs[torch.randperm(len(dirs), generator=g)[:k]].clone()
    for _ in range(iters):
        assign = (dirs @ centers.T).argmax(1)
        for j in range(k):
            members = dirs[assign == j]
            if len(members):
                centers[j] = F.normalize(members.mean(0), dim=0)
    return centers, (dirs @ centers.T).argmax(1)


def init_dictionary(teacher):
    """Per layer: K directions (k-means of the teacher's usable slot directions) with the cluster-mean centre and target scalars."""
    dirs, cens, t01, t99 = [], [], [], []
    for layer in range(N_LAYERS):
        t = teacher[layer]
        use = t["usable"]
        centers, assign = spherical_kmeans(t["direction"][use], K, seed=layer)
        d, c, a, b = t["direction"][use], t["center"][use], t["t01"][use], t["t99"][use]
        dirs.append(centers)
        cens.append(torch.stack([c[assign == j].mean(0) if (assign == j).any() else c.mean(0) for j in range(K)]))
        t01.append(torch.stack([a[assign == j].mean() if (assign == j).any() else a.mean() for j in range(K)]))
        t99.append(torch.stack([b[assign == j].mean() if (assign == j).any() else b.mean() for j in range(K)]))
    return torch.stack(dirs), torch.stack(cens), torch.stack(t01), torch.stack(t99)


# ------------------------------------------------------------------ the student
class Student(nn.Module):
    """variant: static (layer only), state (layer + state), state_pos (+ offset from the prompt end)."""
    def __init__(self, variant, dictionary):
        super().__init__()
        self.variant = variant
        dirs, cens, t01, t99 = dictionary
        self.dirs, self.cens = nn.Parameter(dirs.clone()), nn.Parameter(cens.clone())
        self.t01, self.t99 = nn.Parameter(t01.clone()), nn.Parameter(t99.clone())
        self.keys = nn.Parameter(torch.randn(N_LAYERS, K, DQ) * 0.1)
        self.layer_emb = nn.Embedding(N_LAYERS, DL)
        n_in = {"static": DL, "state": DIM + DL, "state_pos": DIM + DL + 2}[variant]
        self.query = nn.Sequential(nn.Linear(n_in, 512), nn.GELU(), nn.Linear(512, DQ))

    def forward(self, x, layer, from_end=None):
        if torch.is_tensor(layer):
            layer_ids = layer.long()
            emb = self.layer_emb(layer_ids)
            dirs, cens, t01, t99, keys = (self.dirs[layer_ids], self.cens[layer_ids],
                                            self.t01[layer_ids], self.t99[layer_ids], self.keys[layer_ids])
        else:
            layer_ids = None
            emb = self.layer_emb.weight[layer].expand(len(x), -1)
            dirs, cens, t01, t99, keys = self.dirs[layer], self.cens[layer], self.t01[layer], self.t99[layer], self.keys[layer]
        if self.variant == "static":
            feats = emb
        else:
            unit = x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)  # RMS-normalised state, parameter-free
            parts = [unit, emb]
            if self.variant == "state_pos":
                fe = from_end.float()
                parts.append(torch.stack([torch.log1p(fe) / 5, fe.clamp(max=63) / 63], -1))
            feats = torch.cat(parts, -1)
        queries = self.query(feats)
        if layer_ids is None:
            logits = queries @ keys.T
        else:
            logits = torch.einsum("nd,nkd->nk", queries, keys)
        attn = torch.softmax(logits / math.sqrt(DQ), -1)
        if layer_ids is None:
            out = (attn @ dirs, attn @ cens, attn @ t01, attn @ t99)
        else:
            out = (torch.einsum("nk,nkd->nd", attn, dirs),
                   torch.einsum("nk,nkd->nd", attn, cens),
                   (attn * t01).sum(-1), (attn * t99).sum(-1))
        return F.normalize(out[0], dim=-1), out[1], out[2], out[3]


def edit_energy_loss(x, d_s, c_s, zstar_s, d_t, c_t, zstar_t):
    """|| student edit - teacher edit ||^2 over the teacher edit energy (batch-aggregated, so tiny teacher edits cannot blow it up)."""
    z_s, z_t = ((x - c_s) * d_s).sum(-1), ((x - c_t) * d_t).sum(-1)
    edit_s, edit_t = (z_s - zstar_s).unsqueeze(-1) * d_s, (z_t - zstar_t).unsqueeze(-1) * d_t
    return (edit_s - edit_t).pow(2).sum() / (edit_t.pow(2).sum() + 1e-6)


def distill_loss(student, x, layer, teacher_t, from_end=None):
    """x [N, D] pre-edit states at `layer`; teacher_t = (d_t, c_t, t01_t, t99_t) gathered per token."""
    d_t, c_t, t01_t, t99_t = teacher_t
    d_s, c_s, t01_s, t99_s = student(x, layer, from_end)
    zero = torch.zeros(len(x), device=x.device)
    erase = edit_energy_loss(x, d_s, c_s, zero, d_t, c_t, zero)
    switch = 0.5 * (edit_energy_loss(x, d_s, c_s, t01_s, d_t, c_t, t01_t) + edit_energy_loss(x, d_s, c_s, t99_s, d_t, c_t, t99_t))
    cos = 1 - (d_s * d_t).sum(-1).mean()
    scale = ((x - c_t) * d_t).sum(-1).std().clamp_min(1e-3)
    scalars = F.huber_loss(t01_s / scale, t01_t / scale) + F.huber_loss(t99_s / scale, t99_t / scale)
    return erase + switch + 0.2 * cos + 0.1 * scalars, {"erase": float(erase.detach()), "switch": float(switch.detach()), "cos": float(cos.detach())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "train", "run"), required=True)
    parser.add_argument("--variant", choices=("static", "state", "state_pos"), default="state")
    parser.add_argument("--steps", type=int, default=None, help="optional batch limit for a resumable short run")
    parser.add_argument("--k", type=int, default=K, help="dictionary size; checkpoints are separated by K")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    K = args.k
    import contextual_student_stages as stages
    if args.stage == "smoke":
        stages.smoke()
    elif args.stage == "train":
        stages.train(args.variant, args.steps, K)
    else:
        stages.run(args.variant, K)
