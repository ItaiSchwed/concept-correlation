"""Shared helpers for the adapter-speed research.

Speed depends on tensor shapes and ops, not on weight values, so we benchmark a
random-weight model that has Qwen3-1.7B's exact architecture. The trained
autoencoders (the "adapter") are the real ones from training_artifacts/.
"""
import sys
import time
import statistics
from pathlib import Path

import dill
import torch
from transformers import AutoModelForCausalLM, GenerationConfig, Qwen3Config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # lets dill unpickle `modules.structs` etc.

DEVICE = torch.device("mps")
DTYPE = torch.bfloat16
TARGET_LAYER = 27  # last transformer layer of Qwen3-1.7B (28 layers)

AE_IDS = {
    "plain": "layer_27_last_token_pooling",  # latent 2048, no preprocessing
    "norm": "layer_27_last_token_pooling_norm_transformation",  # latent 512
    "scale": "layer_27_last_token_pooling_scale_transformation",  # latent 4096
}


def build_qwen3_random(seed: int = 0):
    """Qwen3-1.7B architecture (28 layers, d=2048, GQA 16/8 heads), random weights."""
    cfg = Qwen3Config(
        vocab_size=151936, hidden_size=2048, intermediate_size=6144,
        num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
        head_dim=128, max_position_embeddings=40960, rms_norm_eps=1e-6,
        rope_theta=1_000_000.0, tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    with torch.device(DEVICE):
        model = AutoModelForCausalLM.from_config(cfg, dtype=DTYPE)
    return model.eval()


def load_ae(kind: str):
    """Load a trained TrainingResults (encoder, decoder, bounds, transformation)."""
    path = ROOT / "training_artifacts" / "models" / AE_IDS[kind] / "model.dill"
    with open(path, "rb") as f:
        return dill.load(f)


def sync():
    torch.mps.synchronize()


def make_batch(batch: int = 8, seq: int = 96, seed: int = 0, vocab: int = 150000):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, vocab, (batch, seq), generator=gen).to(DEVICE)
    mask = torch.ones_like(ids)
    return ids, mask


def _gen_config(new_tokens: int) -> GenerationConfig:
    # min_new_tokens == max_new_tokens: never stop early, so timings are comparable.
    return GenerationConfig(max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                            do_sample=False, pad_token_id=0, eos_token_id=151645)


def timed(fn, warmup: int = 2, reps: int = 5) -> float:
    """Median wall-clock seconds of fn(), with proper GPU sync around each call."""
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


@torch.inference_mode()
def bench_variant(model, adapter, ids, mask, new_tokens: int = 16, reps: int = 5) -> dict:
    """Prefill latency, per-token decode latency and end-to-end time for one setup.

    adapter: object with .prepare(mask) (called untimed before each run) or None.
    """
    def run(n):
        def go():
            if adapter is not None:
                adapter.prepare(mask)
            model.generate(input_ids=ids, attention_mask=mask, generation_config=_gen_config(n))
        return go

    t1 = timed(run(1), reps=reps)            # prefill + first token
    tn = timed(run(new_tokens), reps=reps)   # prefill + n tokens
    decode_ms = (tn - t1) / (new_tokens - 1) * 1000
    return {"prefill_ms": t1 * 1000, "decode_ms_per_tok": decode_ms, "total_ms": tn * 1000}


def force_greedy(model):
    """Make model.generate() truly greedy.

    Models such as SmolLM3 ship a generation_config.json with do_sample=True, temperature, top_p, and
    recent transformers lets those override a user GenerationConfig whose values merely equal the global
    defaults. So passing do_sample=False silently still SAMPLES. Setting greedy on the model itself fixes it.
    """
    cfg = model.generation_config
    cfg.do_sample, cfg.temperature, cfg.top_p = False, None, None
    return model
