"""torch.compile probe on MPS: does it work, what does the FIRST call cost, is it faster?

Each (AE kind, variant) runs in its own subprocess, because a torch.compile crash on MPS
poisons Dynamo's global state for the rest of the process (we hit this in verify.py).

  python compile_probe.py
"""
import json
import subprocess
import sys
import time

KINDS = ["plain", "norm", "scale"]
VARIANTS = ["fused", "baseline", "fused_compiled", "fused_compiled_static"]


def worker(kind: str, variant: str):
    import torch
    from common import _gen_config, build_qwen3_random, load_ae, make_batch, sync, timed
    from variants import install

    model = build_qwen3_random()
    ids, mask = make_batch(8, 96)
    res = load_ae(kind)
    ad = install(variant, model, res, only_prefill=False)

    @torch.inference_mode()
    def go():
        ad.prepare(mask)
        model.generate(input_ids=ids, attention_mask=mask, generation_config=_gen_config(8))

    sync(); t0 = time.perf_counter()
    go(); sync()
    cold = time.perf_counter() - t0
    steady = timed(go, warmup=1, reps=5)
    print("RESULT " + json.dumps({"cold_s": cold, "steady_ms": steady * 1000}))


def main():
    print(f"{'AE':6} {'variant':24} {'cold start s':>12} {'steady ms (8 tok)':>18}   status")
    for kind in KINDS:
        for variant in VARIANTS:
            p = subprocess.run([sys.executable, __file__, "--worker", kind, variant],
                               capture_output=True, text=True, timeout=900)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            if line:
                r = json.loads(line[7:])
                print(f"{kind:6} {variant:24} {r['cold_s']:12.1f} {r['steady_ms']:18.1f}   ok", flush=True)
            else:
                err = [l for l in p.stderr.splitlines() if "Error" in l]
                msg = (err[-1] if err else p.stderr.strip().splitlines()[-1])[:90]
                print(f"{kind:6} {variant:24} {'-':>12} {'-':>18}   FAILED: {msg}", flush=True)
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
