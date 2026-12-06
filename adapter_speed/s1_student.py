"""S1 students: three ways to predict (unit direction d, three positions p_erase / p_1% / p_99%) from a token state and a layer.

The edit is exact and rank-one:  x' = x - ((x . d) - p) d      (p = position along d to move the state to).
This equals the old  x' = x - (z - z*) d  with z = (x - c) . d, p_erase = c . d, p_k = c . d + t_k, so only the scalar c . d ever mattered.

  m0  layer only         learned (d, p) per layer, no network
  m1  direct head        MLP(state, layer) -> d, p  (per-layer bias, zero-initialised heads, so it starts at m0)
  m2  dictionary         attention over K atoms per layer (the old design, centre vector dropped)

Scalars are predicted in per-layer units:  p = m_l + sigma_l * p_tilde  (m_l, sigma_l from the teacher's train maps).
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_student as cs  # noqa: E402  (teacher loading, spherical k-means)

N_LAYERS, DIM = cs.N_LAYERS, cs.DIM
K, DQ, DL, HID = 64, 128, 32, 512
MODELS = ("m0", "m1", "m2")


# ------------------------------------------------------------------ teacher targets
def load_targets():
    """-> blob, {layer: {direction [S,D], p [S,3], usable [S]}}, m [L], sigma [L]."""
    blob, teacher = cs.load_teacher()
    out, means, spreads = {}, [], []
    for layer in range(N_LAYERS):
        t = teacher[layer]
        direction, usable = t["direction"], t["usable"]
        p0 = (t["center"] * direction).sum(-1)
        p = torch.stack([p0, p0 + t["t01"], p0 + t["t99"]], -1)
        out[layer] = {"direction": direction, "p": p, "usable": usable}
        means.append(p0[usable].mean())
        spreads.append((p[usable] - means[-1]).std())
    return blob, out, torch.stack(means), torch.stack(spreads).clamp_min(1e-3)


def layer_defaults(targets, m, sigma):
    """Per layer: mean unit direction over usable slots, and the mean p in normalised units."""
    dirs, ptil = [], []
    for layer in range(N_LAYERS):
        t = targets[layer]
        use = t["usable"]
        dirs.append(F.normalize(t["direction"][use].mean(0), dim=0))
        ptil.append((t["p"][use].mean(0) - m[layer]) / sigma[layer])
    return torch.stack(dirs), torch.stack(ptil)


# ------------------------------------------------------------------ models
class Student(nn.Module):
    """Common part: per-layer units. forward(x [N,D] raw state, layer int) -> (d [N,D] unit, p [N,3] raw units)."""
    def __init__(self, m, sigma):
        super().__init__()
        self.register_buffer("m", m.clone())
        self.register_buffer("sigma", sigma.clone())

    def raw(self, layer, p_tilde):
        return self.m[layer] + self.sigma[layer] * p_tilde

    @staticmethod
    def rms_unit(x):
        return x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)


class LayerOnly(Student):
    def __init__(self, targets, m, sigma):
        super().__init__(m, sigma)
        dirs, ptil = layer_defaults(targets, m, sigma)
        self.dirs, self.ptil = nn.Parameter(dirs), nn.Parameter(ptil)

    def forward(self, x, layer):
        d = F.normalize(self.dirs[layer], dim=-1).expand(len(x), -1)
        return d, self.raw(layer, self.ptil[layer]).expand(len(x), -1)


class DirectHead(Student):
    def __init__(self, targets, m, sigma):
        super().__init__(m, sigma)
        dirs, ptil = layer_defaults(targets, m, sigma)
        self.base_dir, self.base_p = nn.Parameter(dirs), nn.Parameter(ptil)
        self.layer_emb = nn.Embedding(N_LAYERS, DL)
        self.trunk = nn.Sequential(nn.Linear(DIM + DL, HID), nn.GELU())
        self.head_d, self.head_p = nn.Linear(HID, DIM), nn.Linear(HID, 3)
        for head in (self.head_d, self.head_p):          # start exactly at the layer-only model
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x, layer):
        emb = self.layer_emb.weight[layer].expand(len(x), -1)
        h = self.trunk(torch.cat([self.rms_unit(x), emb], -1))
        d = F.normalize(self.base_dir[layer] + self.head_d(h), dim=-1)
        return d, self.raw(layer, self.base_p[layer] + self.head_p(h))


class Dictionary(Student):
    def __init__(self, targets, m, sigma, k=K):
        super().__init__(m, sigma)
        dirs, pvals = [], []
        for layer in range(N_LAYERS):
            t, use = targets[layer], targets[layer]["usable"]
            centers, assign = cs.spherical_kmeans(t["direction"][use], k, seed=layer)
            p_til = (t["p"][use] - m[layer]) / sigma[layer]
            dirs.append(centers)
            pvals.append(torch.stack([p_til[assign == j].mean(0) if (assign == j).any() else p_til.mean(0) for j in range(k)]))
        self.dirs, self.pvals = nn.Parameter(torch.stack(dirs)), nn.Parameter(torch.stack(pvals))
        self.keys = nn.Parameter(torch.randn(N_LAYERS, k, DQ) * 0.1)
        self.layer_emb = nn.Embedding(N_LAYERS, DL)
        self.query = nn.Sequential(nn.Linear(DIM + DL, HID), nn.GELU(), nn.Linear(HID, DQ))

    def forward(self, x, layer):
        emb = self.layer_emb.weight[layer].expand(len(x), -1)
        q = self.query(torch.cat([self.rms_unit(x), emb], -1))
        attn = torch.softmax(q @ self.keys[layer].T / DQ ** 0.5, -1)
        return F.normalize(attn @ self.dirs[layer], dim=-1), self.raw(layer, attn @ self.pvals[layer])


def build(name, targets, m, sigma):
    return {"m0": LayerOnly, "m1": DirectHead, "m2": Dictionary}[name](targets, m, sigma)


class LegacyView(nn.Module):
    """Presents a student as (d, centre, t01, t99) so the existing StudentWall hook runs it unchanged.
    centre = p_erase * d gives (x - centre) . d = x . d - p_erase; t_k = p_k - p_erase."""
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, x, layer_ids, from_end=None):
        d, p = self.student(x, int(layer_ids[0]))
        return d, p[:, :1] * d, p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]


# ------------------------------------------------------------------ loss
def edit_terms(x, d_s, p_s, d_t, p_t):
    """Squared distance between the student's and the teacher's edit, and the teacher's edit energy."""
    e_s = ((x * d_s).sum(-1) - p_s).unsqueeze(-1) * d_s
    e_t = ((x * d_t).sum(-1) - p_t).unsqueeze(-1) * d_t
    return (e_s - e_t).pow(2).sum(), e_t.pow(2).sum()


def distill_loss(student, x, layer, d_t, p_t, sigma):
    """x [N,D] pre-edit states at `layer`; (d_t [N,D], p_t [N,3]) teacher targets for each token's slot."""
    d_s, p_s = student(x, layer)
    ratios = []
    for k in range(3):                                   # erase, 1%, 99%
        miss, energy = edit_terms(x, d_s, p_s[:, k], d_t, p_t[:, k])
        ratios.append(miss / (energy + 1e-6))
    cos = 1 - (d_s * d_t).sum(-1).mean()
    scalars = F.huber_loss(p_s / sigma, p_t / sigma)
    loss = ratios[0] + 0.5 * (ratios[1] + ratios[2]) + 0.2 * cos + 0.1 * scalars
    return loss, {"erase": float(ratios[0].detach()), "cos": float(cos.detach())}
