"""Are the fast variants numerically the same as the notebook's AETransformation?

Ground truth = the exact neutral-AE math in fp32, applied to the raw layer-27 output.
For each AE kind and variant we report, on a right-padded batch of mixed lengths:
  err vs truth   norm of (variant - truth) at the edited positions, as % of the size of
                 the intervention itself (||truth - raw||). 0.5% = tiny, 100% = garbage.
  untouched      every position the adapter should not edit is bit-identical to raw
  logit gap      how much of the intervention's effect on the next-token logits the
                 variant fails to reproduce (relative to the baseline's own effect)
A fast variant is "safe" if its error vs truth is not worse than the baseline's.
"""
import sys
import torch

from common import DEVICE, TARGET_LAYER, build_qwen3_random, load_ae
from variants import install

# fused_compiled lives in compile_probe.py: a torch.compile crash on MPS poisons Dynamo's
# global state for the whole process, so it must never share a process with these.
ORDER = ["baseline_nocompile", "lean", "fused", "fused_fp32", "baseline"]
REFERENCE = "baseline_nocompile"


def mixed_batch(batch=16, max_len=96, seed=1):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(20, max_len + 1, (batch,), generator=g)
    ids = torch.randint(1000, 150000, (batch, max_len), generator=g)
    mask = (torch.arange(max_len)[None, :] < lens[:, None]).long()
    return ids.to(DEVICE), mask.to(DEVICE)


@torch.inference_mode()
def run(model, ids, mask, adapter=None):
    """Returns (layer-27 output as the next module sees it, logits at last real token)."""
    captured = {}

    def grab(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        captured["hs"] = hs.clone()

    if adapter is not None:
        adapter.prepare(mask)
    h = model.model.layers[TARGET_LAYER].register_forward_hook(grab)  # runs AFTER the adapter
    logits = model(input_ids=ids, attention_mask=mask).logits
    h.remove()
    last = mask.sum(1) - 1
    return captured["hs"], logits[torch.arange(len(ids)), last].float()


@torch.inference_mode()
def fp32_truth(res, x):
    """Exact sequential encode -> zero annotation -> decode in fp32."""
    E, D = res.models.encoder.fc, res.models.decoder.fc
    meta = res.transformation_metadata
    kind = meta.type if meta else None
    x = x.float().cpu()
    if kind == "scale":
        s, mu = meta.data.std.float().cpu() + 1e-5, meta.data.mean.float().cpu()
        xt = (x - mu) / s
    elif kind == "norm":
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        xt = x / rms
    else:
        xt = x
    z = xt @ E.weight.float().cpu().T + E.bias.float().cpu()
    z[:, -1] = 0
    y = z @ D.weight.float().cpu().T + D.bias.float().cpu()
    if kind == "scale":
        y = y * s + mu
    elif kind == "norm":
        y = y * rms
    return y.to(x.device)


def main():
    model = build_qwen3_random()
    ids, mask = mixed_batch()
    last = mask.sum(1) - 1
    edited = torch.zeros_like(mask, dtype=torch.bool)
    edited[torch.arange(len(ids)), last] = True

    raw_hs, raw_logits = run(model, ids, mask)
    print(f"{'AE':6} {'variant':20} {'err vs truth':>13} {'untouched':>10} {'logit gap':>10}")
    for kind in ["plain", "norm", "scale"]:
        res = load_ae(kind)
        truth = fp32_truth(res, raw_hs[edited].cpu())
        shift = (truth.to(DEVICE) - raw_hs[edited].float()).norm()
        outputs = {}
        for name in ORDER:
            try:
                ad = install(name, model, res, only_prefill=False)
                outputs[name] = run(model, ids, mask, ad)
                ad.remove()
            except Exception as e:
                torch._dynamo.reset()
                print(f"{kind:6} {name:20} FAILED: {type(e).__name__}: {str(e)[:70]}")
        ref_logits = outputs[REFERENCE][1]
        effect = (ref_logits - raw_logits).norm()
        for name, (hs, logits) in outputs.items():
            err = ((hs[edited].float() - truth.to(DEVICE)).norm() / shift).item()
            untouched = torch.equal(hs[~edited], raw_hs[~edited])
            gap = ((logits - ref_logits).norm() / effect).item()
            print(f"{kind:6} {name:20} {err:13.3%} {str(untouched):>10} {gap:10.2%}")
        print()


if __name__ == "__main__":
    sys.exit(main())
