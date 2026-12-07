"""S1 readout student: ONE plain MLP that predicts the logit-form readout (w, beta0) of the edit.  See edit_parameterization.html.

    l(x) = w . x + beta0            humor coordinate; -1 / 0 / +1 are the 1% / 50% / 99% points of the readout
    x'   = x - (l(x) - l*) w / |w|^2

The network outputs exactly two things per token: w [N, 2048] and beta0 [N].  The beta0 head also receives the (unscaled) w.
Stored constants are per layer only (`scale`, a buffer); nothing per phrasing, no dictionary, no per-layer base vectors.
Teacher targets (fixed phrasing, closed form):  w_T = d / h,  beta0_T = -(mu . d) / h,  with  h = kappa / a  and  kappa = ln 99.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_student as cs  # noqa: E402  (teacher loading)

N_LAYERS, DIM = cs.N_LAYERS, cs.DIM
DL, HID, DEPTH, BETA_HID = 32, 1024, 2, 128  # layer embedding, trunk width, trunk hidden layers, hidden width of the beta0 head
INIT_W = 0.045                              # w head init std = INIT_W / sqrt(hidden), so that |w_raw| starts near 1 (0.002 at width 512)
LEVELS, LEVEL_WEIGHTS = (0.0, -1.0, 1.0), (1.0, 0.5, 0.5)       # l* = erase, 1%, 99%
W_READ, W_COS, W_SCALE = 0.5, 0.2, 0.1      # reading loss, direction, scale


# ------------------------------------------------------------------ teacher targets
def layer_targets(t):
    """One layer in contextual_student.load_teacher format -> direction d, step h = kappa / a, position p0 = mu . d, usable.
    h = (t99 - t01) / 2: the calibration offset b cancels, and b itself is dropped (it moves the 1% / 99% targets by 0.4% of h, median)."""
    usable = t["usable"]
    h = torch.where(usable, (t["t99"] - t["t01"]) / 2, torch.ones_like(t["t99"]))
    return {"direction": t["direction"], "h": h, "p0": (t["center"] * t["direction"]).sum(-1), "usable": usable}


def load_targets():
    """-> blob, {layer: {direction [S,D], h [S], p0 [S], usable [S]}}, scale [L] with scale_l = 1 / median h over the layer's usable slots."""
    blob, teacher = cs.load_teacher()
    out = {layer: layer_targets(teacher[layer]) for layer in range(N_LAYERS)}
    medians = torch.stack([out[layer]["h"][out[layer]["usable"]].median() for layer in range(N_LAYERS)])
    return blob, out, 1.0 / medians


def teacher_readout(targets, layer, slots, device):
    """(w_T [N,D], beta0_T [N]) for the slot of each token."""
    t, s = targets[layer], slots.cpu()
    h = t["h"][s].to(device)
    return t["direction"][s].to(device) / h.unsqueeze(-1), -t["p0"][s].to(device) / h


# ------------------------------------------------------------------ model
class Readout(nn.Module):
    """forward(x [N,D] raw state, layer int) -> (w [N,D], beta0 [N]).  Nothing else is produced."""
    def __init__(self, scale, hidden=HID, beta_hidden=BETA_HID, depth=DEPTH):
        super().__init__()
        self.register_buffer("scale", scale.clone())
        self.layer_emb = nn.Embedding(N_LAYERS, DL)
        blocks = [nn.Linear(DIM + DL, hidden), nn.GELU()]
        for _ in range(depth - 1):
            blocks += [nn.Linear(hidden, hidden), nn.GELU()]
        self.trunk = nn.Sequential(*blocks)
        self.head_w = nn.Linear(hidden, DIM)
        self.head_b = nn.Sequential(nn.Linear(hidden + DIM, beta_hidden), nn.GELU(), nn.Linear(beta_hidden, 1))
        nn.init.normal_(self.head_w.weight, std=INIT_W / hidden ** 0.5)
        nn.init.zeros_(self.head_w.bias)
        nn.init.normal_(self.head_b[2].weight, std=0.01)
        nn.init.zeros_(self.head_b[2].bias)

    @staticmethod
    def rms_unit(x):
        return x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)

    def forward(self, x, layer):
        emb = self.layer_emb.weight[layer].expand(len(x), -1)
        h = self.trunk(torch.cat([self.rms_unit(x), emb], -1))
        w_raw = self.head_w(h)                                                  # O(1) per layer; the fixed per-layer constant sets the size of w
        beta0 = self.head_b(torch.cat([h, w_raw], -1)).squeeze(-1)             # the beta0 head sees the predicted w
        return self.scale[layer] * w_raw, beta0


def parameter_counts(model):
    counts = {}
    for name, p in model.named_parameters():
        counts[name.split(".")[0]] = counts.get(name.split(".")[0], 0) + p.numel()
    return counts


class LegacyView(nn.Module):
    """Presents the student as (d, centre, t01, t99) so the existing StudentWall hook runs it unchanged.
    d = w / |w|;  centre = p_erase d with p_erase = -beta0 / |w| (the neutral plane), so z = (x - centre) . d = l(x) / |w|;
    targets 0 / -1/|w| / +1/|w|  give exactly  x' = x - (l - l*) w / |w|^2."""
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, x, layer_ids, from_end=None):
        w, beta0 = self.student(x, int(layer_ids[0]))
        norm = w.norm(dim=-1).clamp_min(1e-6)
        d = w / norm.unsqueeze(-1)
        return d, (-beta0 / norm).unsqueeze(-1) * d, -1.0 / norm, 1.0 / norm


# ------------------------------------------------------------------ readout and edit
def humor_coordinate(x, w, beta0):
    return (x * w).sum(-1) + beta0


def squared_norm(w):
    return (w * w).sum(-1).clamp_min(1e-12)


def edit_miss(l_s, n_s, l_t, n_t, g, level):
    """Sums over tokens of |edit_student - edit_teacher|^2 and |edit_teacher|^2 for the edit  c w,  c = (l - level) / |w|^2,
    without building [N, D] tensors:  |c_s w_s - c_t w_t|^2 = c_s^2 n_s - 2 c_s c_t g + c_t^2 n_t   (g = w_s . w_t)."""
    c_s, c_t = (l_s - level) / n_s, (l_t - level) / n_t
    miss = (c_s ** 2 * n_s - 2 * c_s * c_t * g + c_t ** 2 * n_t).clamp_min(0)
    return miss.sum(), (c_t ** 2 * n_t).sum()


def distill_loss(student, x, layer, w_t, beta_t):
    """x [N,D] pre-edit states at `layer`; (w_t [N,D], beta_t [N]) teacher readout of each token's slot."""
    w_s, beta_s = student(x, layer)
    l_s, l_t = humor_coordinate(x, w_s, beta_s), humor_coordinate(x, w_t, beta_t)
    n_s, n_t, g = squared_norm(w_s), squared_norm(w_t), (w_s * w_t).sum(-1)
    ratios = []
    for level in LEVELS:                                                        # erase, 1%, 99%
        miss, energy = edit_miss(l_s, n_s, l_t, n_t, g, level)
        ratios.append(miss / (energy + 1e-6))
    cos_gap = (1 - g / (n_s.sqrt() * n_t.sqrt())).mean()
    reading = F.huber_loss(l_s, l_t)                                            # in l units: 1 = neutral to the 99% point
    scale = F.huber_loss(0.5 * n_s.log(), 0.5 * n_t.log())                      # log |w|
    loss = sum(wt * r for wt, r in zip(LEVEL_WEIGHTS, ratios)) + W_READ * reading + W_COS * cos_gap + W_SCALE * scale
    return loss, {"erase": float(ratios[0].detach()), "cos": float(cos_gap.detach()), "reading": float(reading.detach())}
