"""Does the notebook's `ae_input_only` mode ever intervene inside generate()?

Replays model_level_analysis.generate_responses' exact flag sequence on the notebook's own
AETransformation (apply_only_to_input=True) and counts how often the AE really runs
(AETransformation appends one value to last_dim_values per row each time it edits).
"""
import torch

from common import _gen_config, build_qwen3_random, load_ae, make_batch
from variants import BaselineAdapter


@torch.inference_mode()
def main():
    model = build_qwen3_random()
    ids, mask = make_batch(8, 96)
    ad = BaselineAdapter(load_ae("plain"), compile_ae=False).install(model, only_prefill=False)
    t = ad.t
    t.set_apply_only_to_input(True)          # the "ae_input_only" job
    ad.prepare(mask)                         # set_attention_mask + reset_metrics

    t.set_is_generation_step(False)          # --- harness step 1: extra forward
    model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    after_extra_forward = len(t.last_dim_values) // len(ids)

    t.set_is_generation_step(True)           # --- harness step 2: generate()
    model.generate(input_ids=ids, attention_mask=mask, generation_config=_gen_config(10))
    after_generate = len(t.last_dim_values) // len(ids)

    print(f"AE edits (per row) after the extra forward : {after_extra_forward}")
    print(f"AE edits (per row) after generate(10 steps): {after_generate}   "
          f"<- edits made INSIDE generate: {after_generate - after_extra_forward}")


if __name__ == "__main__":
    main()
