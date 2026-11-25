"""Where does the wall-clock go in the notebook's eval loop?

Emulates model_level_analysis.generate_responses for one batch of 8 prompts:
  1. an extra full forward with output_hidden_states=True (thrown away, only for MSE print)
  2. wrapped_layer.get_metrics()
  3. model.generate(...)
Token counts come from the stored real responses: raw/noise/input_only answers stop at EOS
after ~3 steps ("Humorous"=2 tokens + EOS); ae_all_steps emits junk that never hits EOS, so
it always runs all max_new_tokens=10 steps.
"""
import torch

from common import _gen_config, build_qwen3_random, load_ae, make_batch, timed
from variants import install

EOS_STEPS, JUNK_STEPS = 3, 10


@torch.inference_mode()
def batch_cost(model, adapter, ids, mask, steps, extra_forward, metrics=False):
    def go():
        if adapter is not None:
            adapter.prepare(mask)
        if extra_forward:
            model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            if metrics and hasattr(adapter, "t"):
                adapter.t.get_metrics()
        model.generate(input_ids=ids, attention_mask=mask, generation_config=_gen_config(steps))
    return timed(go, warmup=2, reps=7) * 1000


def main():
    model = build_qwen3_random()
    ids, mask = make_batch(8, 96)
    res = load_ae("plain")

    rows = []

    def scenario(label, variant, only_prefill, steps, extra_forward, metrics=False):
        ad = install(variant, model, res, only_prefill) if variant else None
        ms = batch_cost(model, ad, ids, mask, steps, extra_forward, metrics)
        if ad:
            ad.remove()
        rows.append((label, ms))

    scenario("A raw, notebook harness (extra fwd, 3 steps)", None, False, EOS_STEPS, True)
    scenario("B ae_all_steps, notebook as-is (baseline hook, extra fwd, 10 junk steps)",
             "baseline", False, JUNK_STEPS, True, metrics=True)
    scenario("C ae_all_steps, fused hook, extra fwd removed (still 10 junk steps)",
             "fused", False, JUNK_STEPS, False)
    scenario("D ae_all_steps, fused hook, junk fixed -> stops at EOS (3 steps), no extra fwd",
             "fused", False, EOS_STEPS, False)
    scenario("E fused, prefill-only, no extra fwd (3 steps)", "fused", True, EOS_STEPS, False)
    scenario("F raw, extra fwd removed (3 steps)", None, False, EOS_STEPS, False)

    base = rows[0][1]
    print(f"{'scenario':84} {'ms/batch':>9} {'vs A':>8}")
    for label, ms in rows:
        print(f"{label:84} {ms:9.1f} {ms / base:7.2f}x")


if __name__ == "__main__":
    main()
