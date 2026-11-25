"""Speed benchmark: raw model vs every adapter variant.

  python bench.py                       # batch 8, 96-token prompts, 16 new tokens
  python bench.py --batch 1 --kinds plain
Results are printed and saved to results/bench_b{batch}_s{seq}_n{new}.json
"""
import argparse
import json
from pathlib import Path

from common import bench_variant, build_qwen3_random, load_ae, make_batch
from variants import install

VARIANTS = ["baseline", "baseline_nocompile", "lean", "fused", "fused_fp32"]
RESULTS_DIR = Path(__file__).parent / "results"


def pct(x, base):
    return f"{(x / base - 1) * 100:+7.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--kinds", nargs="+", default=["plain", "norm", "scale"])
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    args = ap.parse_args()

    model = build_qwen3_random()
    ids, mask = make_batch(args.batch, args.seq)
    kw = dict(new_tokens=args.new, reps=args.reps)

    raw = bench_variant(model, None, ids, mask, **kw)
    results = {"raw": raw}
    print(f"batch={args.batch} prompt={args.seq} new={args.new}")
    print(f"{'AE':6} {'variant':20} {'steps':12} {'prefill ms':>10} {'ms/token':>9} {'total ms':>9} "
          f"{'decode vs raw':>14} {'total vs raw':>13}")
    print(f"{'-':6} {'raw':20} {'-':12} {raw['prefill_ms']:10.1f} {raw['decode_ms_per_tok']:9.2f} "
          f"{raw['total_ms']:9.1f} {'':>14} {'':>13}")

    for kind in args.kinds:
        res = load_ae(kind)
        for name in args.variants:
            for only_prefill in (False, True):
                steps = "prefill_only" if only_prefill else "all_steps"
                ad = install(name, model, res, only_prefill=only_prefill)
                r = bench_variant(model, ad, ids, mask, **kw)
                ad.remove()
                results[f"{kind}/{name}/{steps}"] = r
                print(f"{kind:6} {name:20} {steps:12} {r['prefill_ms']:10.1f} {r['decode_ms_per_tok']:9.2f} "
                      f"{r['total_ms']:9.1f} {pct(r['decode_ms_per_tok'], raw['decode_ms_per_tok']):>14} "
                      f"{pct(r['total_ms'], raw['total_ms']):>13}", flush=True)
        print()

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"bench_b{args.batch}_s{args.seq}_n{args.new}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
