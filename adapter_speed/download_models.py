# /// script
# requires-python = ">=3.9"
# dependencies = ["huggingface_hub>=0.34"]
# ///
"""Download the candidate base models (public, ungated, no token needed) to ~/hf_models.

  uv run download_models.py              # download everything, then verify
  uv run download_models.py --check      # only verify what is already on disk (no network)
  uv run download_models.py --no-proxy   # ignore HTTP(S)_PROXY from your shell (e.g. when off VPN)
  uv run download_models.py HuggingFaceTB/SmolLM3-3B     # just one

Resumable: re-run it after an interruption and it continues. ~45 GB in total.
Verification checks every weight shard listed in model.safetensors.index.json exists and is
not truncated, so a half-finished download is reported instead of failing later at load time.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

MODELS = [  # US / European labs only, all Apache-2.0 or MIT
    "HuggingFaceTB/SmolLM3-3B",
    "microsoft/Phi-4-mini-instruct",
    "ibm-granite/granite-4.0-micro",
    "ibm-granite/granite-3.3-2b-instruct",
    "mistralai/Ministral-3-3B-Instruct-2512",
    "google/gemma-4-E4B-it",
]
DEST = Path.home() / "hf_models"
# Skip duplicate formats; we only need safetensors + config + tokenizer files.
IGNORE = ["consolidated*", "original/*", "*.gguf", "*.onnx", "*.bin", "*.pth", "*.msgpack", "*.h5",
          "*.mlpackage/*", "*.mp4", "*.png", "*.jpg"]
PROXY_VARS = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]


def local_dir(repo: str) -> Path:
    return DEST / repo.replace("/", "__")


def verify(repo: str) -> str:
    """Returns 'OK ...' or a description of what is missing."""
    d = local_dir(repo)
    if not (d / "config.json").exists():
        return "MISSING config.json (not downloaded)"
    index = d / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = [p.name for p in d.glob("*.safetensors")] or ["model.safetensors"]
    problems = []
    for s in shards:
        p = d / s
        if not p.exists():
            problems.append(f"missing {s}")
        elif p.stat().st_size < 1_000_000:  # shards are hundreds of MB; tiny = pointer/truncated
            problems.append(f"truncated {s} ({p.stat().st_size} B)")
    if problems:
        return "INCOMPLETE: " + ", ".join(problems)
    gb = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
    return f"OK  {len(shards)} shard(s), {gb:.1f} GB"


def download(repo: str):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, local_dir=local_dir(repo), ignore_patterns=IGNORE, max_workers=4)


def main():
    args = sys.argv[1:]
    check_only = "--check" in args
    if "--no-proxy" in args:
        for v in PROXY_VARS:
            os.environ.pop(v, None)
    repos = [a for a in args if not a.startswith("--")] or MODELS
    DEST.mkdir(exist_ok=True)

    if not check_only:
        for repo in repos:
            print(f"\n=== {repo} -> {local_dir(repo)}", flush=True)
            t0 = time.time()
            try:
                download(repo)
                print(f"--- downloaded in {time.time() - t0:.0f}s", flush=True)
            except Exception as e:  # keep going; the summary below says what failed
                traceback.print_exc()
                print(f"--- FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)

    print("\n##### VERIFY")
    ok = True
    for repo in repos:
        result = verify(repo)
        ok &= result.startswith("OK")
        print(f"{repo:44} {result}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
