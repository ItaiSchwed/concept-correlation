"""Offline metrics for the readout student (no generation).  Everything is computed from token states, the student's (w, beta0) and the
teacher's (w_T, beta0_T); no labels.  Units: l = w . x + beta0, so 1 = from neutral to the 99% point of the teacher's readout.

Rows (each is an erase edit  x' = x - a u  along a unit direction u, judged by the TEACHER's readout l_T):
  student            u = w_S / |w_S|,  a = l_S / |w_S|
  half_A, half_B     the half-data teachers of the noise-ceiling experiment (their own direction and centre)
  random_direction   a fixed random u with the student's centre, as in the behavioural control
Metrics:
  mean_cosine_to_teacher        cos(u, w_T)
  erase_residual_*_ratio        |l_T(x')| / |l_T(x)|  (median and mean over tokens): 0 = the teacher's readout sees nothing left, 1 = untouched
Student only: reading error |l_S - l_T|, its correlation with l_T, |beta0_S - beta0_T|, |log(|w_S| / |w_T|)|, edit miss at l* = 0, -1, +1.
"""
import numpy as np
import torch

import s1_readout as rd

L = rd.N_LAYERS
BANDS = {"L0-11": range(0, 12), "L12-23": range(12, 24), "L24-35": range(24, 36)}


def pooled(per_layer, layers=range(L)):
    found = [t for layer in layers for t in per_layer[layer]]
    return torch.cat(found) if found else torch.empty(0)


def median_ratio(after, before):
    """None when a band has no tokens."""
    return round(float(after.median() / before.median()), 3) if len(before) else None


class Meter:
    def __init__(self):
        self.cos, self.after = {}, {}
        self.before = [[] for _ in range(L)]
        self.miss = np.zeros((len(rd.LEVELS), L, 2))
        self.err = {k: [[] for _ in range(L)] for k in ("reading", "beta0", "log_norm")}
        self.corr = np.zeros((L, 6))                                   # n, sum a, sum b, sum aa, sum bb, sum ab  (a = l_S, b = l_T)

    def add_edit(self, layer, row, l_t, w_t, u, a):
        """Erase-type edit x' = x - a u, judged by the teacher: l_T(x') = l_T(x) - a (w_T . u)."""
        self.cos.setdefault(row, np.zeros((L, 2)))
        self.after.setdefault(row, [[] for _ in range(L)])
        cos = (u * w_t).sum(-1) / rd.squared_norm(w_t).sqrt()
        self.cos[row][layer] += (float(cos.sum()), len(cos))
        self.after[row][layer].append((l_t - a * (w_t * u).sum(-1)).abs().cpu())

    def add_batch(self, layer, x, student, teacher, random_dir, references):
        """student, teacher: (w [N,D], beta0 [N]);  references: {row: (u [N,D], a [N])}."""
        (w_s, b_s), (w_t, b_t) = student, teacher
        l_s, l_t = rd.humor_coordinate(x, w_s, b_s), rd.humor_coordinate(x, w_t, b_t)
        n_s, n_t, g = rd.squared_norm(w_s), rd.squared_norm(w_t), (w_s * w_t).sum(-1)
        for k, level in enumerate(rd.LEVELS):
            self.miss[k, layer] += [float(v) for v in rd.edit_miss(l_s, n_s, l_t, n_t, g, level)]
        self.before[layer].append(l_t.abs().cpu())
        norm_s = n_s.sqrt()
        d_s = w_s / norm_s.unsqueeze(-1)
        self.add_edit(layer, "student", l_t, w_t, d_s, l_s / norm_s)
        r = random_dir.expand_as(d_s)
        self.add_edit(layer, "random_direction", l_t, w_t, r, (x * r).sum(-1) - (-b_s / norm_s) * (d_s * r).sum(-1))
        for row, (u, a) in references.items():
            self.add_edit(layer, row, l_t, w_t, u, a)
        self.err["reading"][layer].append((l_s - l_t).abs().cpu())
        self.err["beta0"][layer].append((b_s - b_t).abs().cpu())
        self.err["log_norm"][layer].append((0.5 * (n_s.log() - n_t.log())).abs().cpu())
        a, b = l_s.cpu().double(), l_t.cpu().double()                   # float64 only on the CPU (the MPS backend has none)
        self.corr[layer] += [len(a), float(a.sum()), float(b.sum()), float((a * a).sum()), float((b * b).sum()), float((a * b).sum())]

    def reading_correlation(self):
        n, sa, sb, saa, sbb, sab = self.corr.T
        ok = n > 1
        cov, va, vb = sab / n - sa * sb / n ** 2, saa / n - (sa / n) ** 2, sbb / n - (sb / n) ** 2
        return float(np.mean(cov[ok] / np.sqrt(np.maximum(va[ok] * vb[ok], 1e-12))))

    def report(self):
        before = pooled(self.before)
        out = {"tokens": len(before), "teacher_reading_abs_before_edit": {"median": round(float(before.median()), 3), "mean": round(float(before.mean()), 3)},
               "rows": {}}
        for row in self.after:
            after = pooled(self.after[row])
            out["rows"][row] = {"mean_cosine_to_teacher": round(float(self.cos[row][:, 0].sum() / self.cos[row][:, 1].sum()), 3),
                                "erase_residual_median_ratio": round(float(after.median() / before.median()), 3),
                                "erase_residual_mean_ratio": round(float(after.mean() / before.mean()), 3)}
        ratio = self.miss[:, :, 0] / np.maximum(self.miss[:, :, 1], 1e-9)
        out["student"] = {
            "edit_miss_ratio_erase_1pct_99pct": [round(float(r.mean()), 3) for r in ratio],
            "erase_residual_median_ratio_by_band": {name: median_ratio(pooled(self.after["student"], layers), pooled(self.before, layers))
                                                    for name, layers in BANDS.items()},
            "median_abs_reading_error": round(float(pooled(self.err["reading"]).median()), 3),
            "reading_correlation_mean_over_layers": round(self.reading_correlation(), 3),
            "median_abs_beta0_error": round(float(pooled(self.err["beta0"]).median()), 3),
            "median_abs_log_norm_error": round(float(pooled(self.err["log_norm"]).median()), 3)}
        return out


def print_table(report):
    print(f"tokens {report['tokens']}   teacher |l_T| before any edit: {report['teacher_reading_abs_before_edit']}")
    print(f"{'row':<20}{'cosine':>8}{'resid med':>11}{'resid mean':>12}")
    for row, v in report["rows"].items():
        print(f"{row:<20}{v['mean_cosine_to_teacher']:>8.3f}{v['erase_residual_median_ratio']:>11.3f}{v['erase_residual_mean_ratio']:>12.3f}")
    print("student:", report["student"])
