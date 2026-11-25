"""Research variants, from "what the notebook does today" to the production FusedAdapter.

Every variant is a forward hook on model.model.layers[TARGET_LAYER] with prepare(mask)/remove().
They differ in exactly one respect each, so the benchmark shows which fix matters:
  baseline           AETransformation exactly as the notebook uses it (torch.compile'd AE)
  baseline_nocompile same, without torch.compile
  lean               own hook: no metrics, no .item()/.tolist() syncs, no clone, in-place
  fused              lean + encoder/decoder folded into ONE matrix (fast_adapter.py)
  fused_fp32         fused with the single GEMM in fp32
`only_prefill=True` leaves decode steps (seq_len==1) completely untouched.
"""
import torch

from common import DEVICE, DTYPE
from fast_adapter import Adapter, FusedAdapter, LastTokenIndexer, rms
from modules.transformations import AETransformation


class BaselineAdapter(Adapter):
    """The repo's AETransformation, as used in model_level_analysis.ipynb."""

    def __init__(self, res, compile_ae: bool):
        self.t = AETransformation(res.models.encoder, res.models.decoder,
                                  res.transformation_metadata, res.latent_dim_bounds,
                                  DTYPE, intervention_mode="neutral").to(DEVICE)
        if compile_ae:
            self.t.encoder = torch.compile(self.t.encoder, mode="reduce-overhead")
            self.t.decoder = torch.compile(self.t.decoder, mode="reduce-overhead")

    def prepare(self, mask):  # the notebook does both of these once per batch
        self.t.set_attention_mask(mask)
        self.t.reset_metrics()

    def apply(self, hs):
        return self.t.transform(hs, attention_mask=None)


class LeanAdapter(Adapter):
    """Same math as AETransformation (neutral), minus all the bookkeeping. Still 2 GEMMs."""

    def __init__(self, res):
        self.kind = res.transformation_metadata.type if res.transformation_metadata else None
        self.enc = res.models.encoder.fc.to(DEVICE, DTYPE)
        self.dec = res.models.decoder.fc.to(DEVICE, DTYPE)
        if self.kind == "scale":
            d = res.transformation_metadata.data
            self.mean, self.std = d.mean.to(DEVICE, DTYPE), d.std.to(DEVICE, DTYPE)
        self.idx = LastTokenIndexer()

    def prepare(self, mask):
        self.idx.prepare(mask)

    @torch.no_grad()
    def apply(self, hs):
        x = self.idx.gather(hs).to(DTYPE)
        r = None
        if self.kind == "scale":
            x = (x - self.mean) / (self.std + 1e-5)
        elif self.kind == "norm":
            r = rms(x).to(DTYPE)
            x = x / r
        z = self.enc(x)
        z[:, -1] = 0  # neutral: annotation dimension = 0
        y = self.dec(z)
        if self.kind == "scale":
            y = y * (self.std + 1e-5) + self.mean
        elif self.kind == "norm":
            y = y * r
        return self.idx.scatter_(hs, y.to(hs.dtype))


MAKERS = {
    "baseline": lambda res: BaselineAdapter(res, compile_ae=True),
    "baseline_nocompile": lambda res: BaselineAdapter(res, compile_ae=False),
    "lean": lambda res: LeanAdapter(res),
    "fused": lambda res: FusedAdapter(res),
    "fused_fp32": lambda res: FusedAdapter(res, fp32=True),
    "fused_compiled": lambda res: FusedAdapter(res, compile_dynamic=True),
    "fused_compiled_static": lambda res: FusedAdapter(res, compile_dynamic=False),
}


def install(name: str, model, res, only_prefill: bool) -> Adapter:
    return MAKERS[name](res).install(model, only_prefill)
