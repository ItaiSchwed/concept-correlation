"""Microbenchmark: cost of ONE adapter call, in isolation (no model, no generate noise).

Shows the adapter's own price per forward and what fraction of one decode step it is.
  decode  = what the hook sees on every generated token  (B x 1 x 2048)
  prefill = what the hook sees on the prompt             (B x 96 x 2048)
`per-call` syncs the GPU after every call; `amortized` syncs once at the end of N calls
(that is the real cost when the GPU pipeline is allowed to run ahead).
"""
import time
import statistics
import torch

from common import DEVICE, DTYPE, load_ae, sync
from fast_adapter import FusedAdapter
from variants import BaselineAdapter, LeanAdapter

DECODE_STEP_MS = 38.0  # measured raw decode step, B=8, from bench.py


class NoOp:
    def prepare(self, mask): pass
    def apply(self, hs): return hs


def make(name, res):
    return {
        "noop (floor)": lambda: NoOp(),
        "baseline": lambda: BaselineAdapter(res, compile_ae=True),
        "baseline_nocompile": lambda: BaselineAdapter(res, compile_ae=False),
        "lean": lambda: LeanAdapter(res),
        "fused": lambda: FusedAdapter(res),
        "fused_fp32": lambda: FusedAdapter(res, fp32=True),
    }[name]()


@torch.inference_mode()
def measure(ad, hs, mask, n=300):
    ad.prepare(mask)
    for _ in range(20):  # warmup (also triggers torch.compile for `baseline`)
        ad.apply(hs)
    sync()
    per = []
    for i in range(n):
        if i % 50 == 0:
            ad.prepare(mask)  # the notebook resets metrics once per batch
        sync(); t0 = time.perf_counter()
        ad.apply(hs)
        sync(); per.append(time.perf_counter() - t0)
    sync(); t0 = time.perf_counter()
    for i in range(n):
        if i % 50 == 0:
            ad.prepare(mask)
        ad.apply(hs)
    sync()
    return statistics.median(per) * 1e6, (time.perf_counter() - t0) / n * 1e6


def main(batch=8, seq=96):
    mask = torch.ones(batch, seq, dtype=torch.long, device=DEVICE)
    print(f"{'AE':6} {'variant':20} | {'decode per-call us':>18} {'amortized us':>13} {'% of step':>9} | "
          f"{'prefill per-call us':>19} {'amortized us':>13}")
    for kind in ["plain", "norm", "scale"]:
        res = load_ae(kind)
        for name in ["noop (floor)", "baseline", "baseline_nocompile", "lean", "fused", "fused_fp32"]:
            ad = make(name, res)
            hs_dec = torch.randn(batch, 1, 2048, device=DEVICE, dtype=DTYPE)
            hs_pre = torch.randn(batch, seq, 2048, device=DEVICE, dtype=DTYPE)
            d_per, d_amo = measure(ad, hs_dec, mask)
            p_per, p_amo = measure(ad, hs_pre, mask)
            print(f"{kind:6} {name:20} | {d_per:18.0f} {d_amo:13.0f} {d_amo / 1000 / DECODE_STEP_MS:9.2%} | "
                  f"{p_per:19.0f} {p_amo:13.0f}", flush=True)
        print()


if __name__ == "__main__":
    main()
