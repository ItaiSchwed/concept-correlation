"""Production adapter: concept-switch autoencoder folded into ONE affine map.

Usage (drop-in for the notebook's forward hook on layers[27]):

    from fast_adapter import FusedAdapter
    adapter = FusedAdapter(training_results, mode="neutral")      # or "positive"/"negative"
    adapter.install(model, only_prefill=False)
    ...
    adapter.prepare(batch_inputs["attention_mask"])               # once per generate() call
    model.generate(**batch_inputs, ...)
    adapter.remove()

Why it is exact: pinning the annotation dimension to a constant makes
encode -> pin -> decode affine in x, so it collapses to  x' = A x + b  (see fold_ae).
Cost: one 2048x2048 GEMM on B tokens (~0.05 ms) instead of 2 GEMMs + 6 host syncs +
a full-tensor clone + Python bookkeeping (~0.5-0.9 ms).
"""
from typing import Optional

import torch
import torch.nn.functional as F

from common import DEVICE, DTYPE, TARGET_LAYER


class Adapter:
    """Owns a forward hook on one decoder layer. Subclasses implement apply(hs) -> hs."""
    handle = None

    def prepare(self, mask):  # untimed bookkeeping before each generate() call
        pass

    def remove(self):
        if self.handle is not None:
            self.handle.remove()

    def install(self, model, only_prefill: bool = False, layer: int = TARGET_LAYER):
        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            if only_prefill and hs.shape[1] == 1:
                return None  # decode step: leave the output untouched
            new = self.apply(hs)
            return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

        self.handle = model.model.layers[layer].register_forward_hook(hook)
        return self


class LastTokenIndexer:
    """Finds the last real token of each row without any GPU->CPU sync.

    padding_side="right" (what the notebook uses): last real token = mask.sum() - 1.
    padding_side="left"  (what HF generate() expects): it is always position -1.
    """

    def __init__(self, padding_side: str = "right"):
        assert padding_side in ("right", "left")
        self.padding_side = padding_side
        self.last_idx = None
        self.rows = None

    def prepare(self, mask):
        if self.padding_side == "right":
            self.last_idx = mask.sum(dim=1).long() - 1
            self.rows = torch.arange(mask.shape[0], device=mask.device)

    def _use_mask(self, hs):
        return hs.shape[1] > 1 and self.last_idx is not None

    def gather(self, hs):
        if hs.shape[1] == 1:
            return hs[:, 0]
        return hs[self.rows, self.last_idx] if self._use_mask(hs) else hs[:, -1]

    def scatter_(self, hs, y):  # in-place: no full-tensor clone
        if hs.shape[1] == 1:
            hs[:, 0] = y
        elif self._use_mask(hs):
            hs[self.rows, self.last_idx] = y
        else:
            hs[:, -1] = y
        return hs


def rms(x, eps: float = 1e-6):
    return torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)


def fold_ae(res, mode: str = "neutral"):
    """Collapse encode -> (pin annotation dim) -> decode into x' = A x + b (+ rms(x)*b).

    With z[-1] pinned to a constant c everything is affine:
      x_hat_t = Wd[:, :-1] (We[:-1] x_t + be[:-1]) + c*Wd[:, -1] + bd  =  A_t x_t + b_t
    and the optional preprocessing stays affine / homogeneous:
      scale: A = diag(s) A_t diag(1/s),  b = s*(b_t - A_t (mu/s)) + mu
      norm : x' = A_t x + rms(x) * b_t        (RMSNorm is positively homogeneous)
    Returns (A [D,D], b [D], rms_scaled: bool), all fp32.
    """
    E, D = res.models.encoder.fc, res.models.decoder.fc
    We, be = E.weight.float(), E.bias.float()
    Wd, bd = D.weight.float(), D.bias.float()
    c = {"neutral": 0.0, "positive": res.latent_dim_bounds.upper,
         "negative": res.latent_dim_bounds.lower}[mode]
    A_t = Wd[:, :-1] @ We[:-1]
    b_t = Wd[:, :-1] @ be[:-1] + c * Wd[:, -1] + bd
    meta = res.transformation_metadata
    kind = meta.type if meta else None
    if kind == "scale":
        s, mu = meta.data.std.float() + 1e-5, meta.data.mean.float()
        return (s[:, None] * A_t) / s[None, :], s * (b_t - A_t @ (mu / s)) + mu, False
    return A_t, b_t, kind == "norm"


class FusedAdapter(Adapter):
    def __init__(self, res, mode: str = "neutral", fp32: bool = False,
                 padding_side: str = "right", compile_dynamic: Optional[bool] = None):
        """compile_dynamic: None = eager (recommended); True/False = torch.compile(dynamic=...)."""
        A, b, rms_scaled = fold_ae(res, mode)
        self._setup(A, b, rms_scaled, fp32, padding_side, compile_dynamic)

    @classmethod
    def from_affine(cls, A, b, fp32: bool = True, padding_side: str = "left"):
        """Any x' = A x + b (e.g. a closed-form eraser), not just a folded autoencoder."""
        self = cls.__new__(cls)
        self._setup(torch.as_tensor(A), torch.as_tensor(b), False, fp32, padding_side, None)
        return self

    def _setup(self, A, b, rms_scaled, fp32, padding_side, compile_dynamic):
        self.rms_scaled = rms_scaled
        self.gemm_dtype = torch.float32 if fp32 else DTYPE
        self.A = A.to(DEVICE, self.gemm_dtype)
        self.b = b.to(DEVICE, self.gemm_dtype)
        self.idx = LastTokenIndexer(padding_side)
        self._core_fn = self._core if compile_dynamic is None else torch.compile(
            self._core, dynamic=compile_dynamic)

    def prepare(self, mask):
        self.idx.prepare(mask)

    def _core(self, x):
        xg = x.to(self.gemm_dtype)
        if self.rms_scaled:  # norm: x' = A x + rms(x) * b
            return F.linear(xg, self.A) + rms(x).to(self.gemm_dtype) * self.b
        return F.linear(xg, self.A, self.b)  # single fused addmm

    @torch.no_grad()
    def apply(self, hs):
        y = self._core_fn(self.idx.gather(hs))
        return self.idx.scatter_(hs, y.to(hs.dtype))


class AllPositionsAdapter(Adapter):
    """Prefill-only hook with one affine map per kind of position.

    tail_maps: [(A, b), ...] for the last prompt token, the one before it, and so on (offsets 1, 2, ...).
    body_map : (A, b) for every other sentence-dependent token (real index >= prefix_len). Positions before
               `prefix_len` (the shared system prompt) are left alone: by causality they are identical for
               every sentence, so they cannot carry its humor.
    Needs left padding (what generate() uses), so offsets from the end are fixed columns.
    """

    def __init__(self, tail_maps, body_map, prefix_len: int, fp32: bool = True):
        self.dtype = torch.float32 if fp32 else DTYPE
        to_dev = lambda m: tuple(torch.as_tensor(t).to(DEVICE, self.dtype) for t in m)
        self.tail = [to_dev(m) for m in tail_maps]
        self.body = to_dev(body_map)
        self.prefix_len = prefix_len
        self.edit_body = None

    def prepare(self, mask):
        real_index = mask.cumsum(1) - 1  # index among the real (non-pad) tokens of each row
        edit = mask.bool() & (real_index >= self.prefix_len)
        edit[:, -len(self.tail):] = False  # these columns are handled by the tail maps
        self.edit_body = edit

    @torch.no_grad()
    def apply(self, hs):
        lin = lambda x, m: F.linear(x.to(self.dtype), m[0], m[1]).to(hs.dtype)
        if hs.shape[1] == 1:  # decode step (only reached when installed with only_prefill=False): the new token
            hs[:, 0] = lin(hs[:, 0], self.body)  # is sentence-like content, so it gets the sentence-token eraser
            return hs
        tails = [lin(hs[:, -k], m) for k, m in enumerate(self.tail, 1)]  # compute everything before writing
        hs[self.edit_body] = lin(hs[self.edit_body], self.body)
        for k, t in enumerate(tails, 1):
            hs[:, -k] = t
        return hs
