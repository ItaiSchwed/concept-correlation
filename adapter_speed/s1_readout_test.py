"""Unit tests for the readout student on synthetic data (CPU, seconds; no model, no teacher files).

  venv/bin/python -W ignore adapter_speed/s1_readout_test.py          (also collectable by pytest)
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_readout as rd  # noqa: E402
import s1_readout_metrics as rm  # noqa: E402

KAPPA = math.log(99)
N, D, LAYER = 24, rd.DIM, 17
DOUBLE = dict(dtype=torch.float64)


class Fixed(nn.Module):
    """A 'student' that returns given (w, beta0) whatever the input."""
    def __init__(self, w, beta0):
        super().__init__()
        self.w, self.beta0 = w, beta0

    def forward(self, x, layer):
        return self.w, self.beta0


def synthetic(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, D, generator=g, **DOUBLE) * 3
    w = torch.randn(N, D, generator=g, **DOUBLE) / (3 * D ** 0.5)          # l = w . x is O(1)
    return x, w, torch.randn(N, generator=g, **DOUBLE) * 0.5, g


def test_outputs_are_exactly_w_and_beta0():
    torch.manual_seed(0)
    net = rd.Readout(torch.ones(rd.N_LAYERS))
    out = net(torch.randn(N, D), LAYER)
    assert isinstance(out, tuple) and len(out) == 2
    assert out[0].shape == (N, D) and out[1].shape == (N,) and all(torch.isfinite(t).all() for t in out)
    counts = rd.parameter_counts(net)
    assert set(counts) == {"layer_emb", "trunk", "head_w", "head_b"}, counts          # no hidden head, no per-layer base vectors
    assert {name for name, _ in net.named_buffers()} == {"scale"}                      # the only stored constant: one number per layer
    print("   parameters by component:", counts)


def test_beta0_head_sees_the_predicted_w():
    torch.manual_seed(0)
    net = rd.Readout(torch.ones(rd.N_LAYERS))
    nn.init.normal_(net.head_b[2].weight, std=1.0)
    x = torch.randn(N, D)
    before = net(x, LAYER)[1]
    net.head_w.bias.data += 1.0                      # changes w only (trunk features are untouched)
    assert not torch.allclose(before, net(x, LAYER)[1], atol=1e-6)


def test_teacher_targets_match_the_formulas():
    g = torch.Generator().manual_seed(1)
    S = 6
    a, b = torch.rand(S, generator=g, **DOUBLE) + 0.5, torch.randn(S, generator=g, **DOUBLE) * 0.05
    d = torch.nn.functional.normalize(torch.randn(S, D, generator=g, **DOUBLE), dim=-1)
    centre = torch.randn(S, D, generator=g, **DOUBLE)
    teacher = {"direction": d, "center": centre, "usable": torch.ones(S, dtype=torch.bool),
               "t01": (-KAPPA - b) / a, "t99": (KAPPA - b) / a}
    targets = {LAYER: rd.layer_targets(teacher)}
    assert torch.allclose(targets[LAYER]["h"], KAPPA / a)                                # h = kappa / a, the offset b cancels
    slots = torch.tensor([0, 2, 5])
    w, beta0 = rd.teacher_readout(targets, LAYER, slots, "cpu")
    x = torch.randn(3, D, **DOUBLE)
    z = ((x - centre[slots]) * d[slots]).sum(-1)
    assert torch.allclose(rd.humor_coordinate(x, w, beta0), a[slots] * z / KAPPA)       # l = a z / kappa (b dropped): -1 / 0 / +1 = 1% / 50% / 99%
    assert torch.allclose(w.norm(dim=-1), a[slots] / KAPPA)                              # |w| = 1 / h


def test_edit_lands_on_the_requested_level():
    x, w, beta0, _ = synthetic()
    for level in rd.LEVELS:
        edited = x - ((rd.humor_coordinate(x, w, beta0) - level) / rd.squared_norm(w)).unsqueeze(-1) * w
        assert torch.allclose(rd.humor_coordinate(edited, w, beta0), torch.full((N,), level, **DOUBLE), atol=1e-9)
        step = edited - x                                                                # the edit is rank one: along w only
        assert torch.allclose((step * w).sum(-1).abs(), step.norm(dim=-1) * w.norm(dim=-1), atol=1e-9)


def test_legacy_view_equals_the_logit_form():
    x, w, beta0, _ = synthetic(2)
    d, centre, t01, t99 = rd.LegacyView(Fixed(w, beta0))(x, torch.full((N,), LAYER))
    z = ((x - centre) * d).sum(-1)
    for target, level in ((torch.zeros(N, **DOUBLE), 0.0), (t01, -1.0), (t99, 1.0)):
        hook = x - (z - target).unsqueeze(-1) * d
        logit_form = x - ((rd.humor_coordinate(x, w, beta0) - level) / rd.squared_norm(w)).unsqueeze(-1) * w
        assert torch.allclose(hook, logit_form, atol=1e-9)


def test_edit_miss_matches_explicit_edits():
    x, w_t, b_t, g = synthetic(3)
    w_s = w_t * 1.3 + torch.randn(N, D, generator=g, **DOUBLE) / (6 * D ** 0.5)
    b_s = b_t + 0.2
    l_s, l_t = rd.humor_coordinate(x, w_s, b_s), rd.humor_coordinate(x, w_t, b_t)
    for level in rd.LEVELS:
        e_s = ((l_s - level) / rd.squared_norm(w_s)).unsqueeze(-1) * w_s
        e_t = ((l_t - level) / rd.squared_norm(w_t)).unsqueeze(-1) * w_t
        miss, energy = rd.edit_miss(l_s, rd.squared_norm(w_s), l_t, rd.squared_norm(w_t), (w_s * w_t).sum(-1), level)
        assert torch.allclose(miss, (e_s - e_t).pow(2).sum()) and torch.allclose(energy, e_t.pow(2).sum())


def test_loss_is_zero_for_the_teacher_and_positive_otherwise():
    x, w_t, b_t, g = synthetic(4)
    loss, info = rd.distill_loss(Fixed(w_t, b_t), x, LAYER, w_t, b_t)
    assert float(loss) < 1e-9 and info["erase"] < 1e-9 and info["reading"] == 0 and info["cos"] < 1e-9
    noisy = w_t * 1.3 + torch.randn(N, D, generator=g, **DOUBLE) / (6 * D ** 0.5)
    assert float(rd.distill_loss(Fixed(noisy, b_t + 0.3), x, LAYER, w_t, b_t)[0]) > 0.01


def test_loss_backward_reaches_every_parameter():
    torch.manual_seed(0)
    net = rd.Readout(torch.ones(rd.N_LAYERS))
    x = torch.randn(N, D) * 3
    w_t = torch.randn(N, D) / (3 * D ** 0.5)
    rd.distill_loss(net, x, LAYER, w_t, torch.randn(N) * 0.5)[0].backward()
    missing = [name for name, p in net.named_parameters() if p.grad is None]
    assert not missing, missing


def test_meter_for_a_perfect_student():
    x, w_t, b_t, _ = synthetic(5)
    l_t = rd.humor_coordinate(x, w_t, b_t)
    d_t = w_t / w_t.norm(dim=-1, keepdim=True)
    meter = rm.Meter()
    meter.add_batch(LAYER, x, (w_t, b_t), (w_t, b_t), torch.nn.functional.normalize(torch.randn(D, **DOUBLE), dim=-1),
                    {"half_A": (d_t, l_t / w_t.norm(dim=-1))})
    report = meter.report()
    student, half, control = (report["rows"][k] for k in ("student", "half_A", "random_direction"))
    assert student["mean_cosine_to_teacher"] == 1.0 and half["mean_cosine_to_teacher"] == 1.0
    assert student["erase_residual_mean_ratio"] < 1e-6 and half["erase_residual_mean_ratio"] < 1e-6
    assert control["erase_residual_mean_ratio"] > 0.8                                    # a random direction removes almost nothing
    s = report["student"]
    assert s["edit_miss_ratio_erase_1pct_99pct"] == [0.0, 0.0, 0.0] and s["median_abs_reading_error"] == 0 and s["reading_correlation_mean_over_layers"] > 0.999


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)} tests passed")
