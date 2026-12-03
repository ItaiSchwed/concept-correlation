"""Paired, task-stratified bootstrap analysis for the prompt-mode generation diagnostic."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PILOT = RESULTS / "generation_prompt_mode_pilot_v2.json"
RATINGS = RESULTS / "generation_prompt_mode_judge_v2.json"
OUT = RESULTS / "generation_prompt_mode_analysis_v2.json"
TASKS = ("Continue", "Rewrite", "Create")
CONDITIONS = ("raw", "wall_off_every_step", "set_funny_L20_every_step")
MODES = ("humorous", "neutral")
METRICS = ("humor", "fluency", "preservation")
N_BOOT = 10_000


def bootstrap_mean(values, rng):
    """Task-balanced CI, resampling shared source IDs jointly for Continue and Rewrite."""
    arrays = {task: np.asarray(values[task], dtype=np.float64) for task in TASKS}
    observed = float(np.mean([array.mean() for array in arrays.values()]))
    draws = np.zeros(N_BOOT, dtype=np.float64)
    source_clusters = (("Continue", "Rewrite"), ("Create",))
    for cluster in source_clusters:
        lengths = {len(arrays[task]) for task in cluster}
        if len(lengths) != 1:
            raise ValueError(f"paired source cluster has mismatched lengths: {cluster}")
        n = lengths.pop()
        indices = rng.integers(0, n, size=(N_BOOT, n))
        for task in cluster:
            draws += arrays[task][indices].mean(axis=1) / len(TASKS)
    return {"mean": observed, "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "n_per_task": {task: len(array) for task, array in arrays.items()}}


def main():
    metadata = json.loads(PILOT.read_text())["metadata"]
    ratings = json.loads(RATINGS.read_text())["ratings"]
    by_id = {row["rating_id"]: row for row in ratings}
    if len(by_id) != len(ratings):
        raise ValueError("duplicate rating IDs")
    counts = {task: len(metadata["tasks"][task]) for task in TASKS}
    expected = sum(counts.values()) * len(MODES) * len(CONDITIONS)
    if len(by_id) != expected:
        raise ValueError(f"expected {expected} ratings, found {len(by_id)}")
    if counts["Continue"] != 2 * counts["Create"] or counts["Rewrite"] != 2 * counts["Create"]:
        raise ValueError(f"unexpected source counts by task: {counts}")

    def rating(task, mode, index, condition, metric):
        item_id = f"{task}_{mode}_{index:02d}_{condition}"
        return by_id[item_id][metric]

    rng = np.random.default_rng(20261129)
    results = {"metadata": {"n_ratings": len(ratings), "n_sources_per_task": counts,
                             "tasks": list(TASKS), "bootstrap_replicates": N_BOOT,
                             "bootstrap_unit": "source index; Continue and Rewrite are resampled jointly, Create separately; task-balanced", 
                             "annotator": "gpt-6-luna; model-only"},
               "condition_means": {}, "paired_prompt_mode_differences": {},
               "paired_intervention_differences": {}, "interaction_differences": {}}

    for metric in METRICS:
        results["condition_means"][metric] = {}
        for mode in MODES:
            results["condition_means"][metric][mode] = {}
            for condition in CONDITIONS:
                per_task = {
                    task: [rating(task, mode, i, condition, metric) for i in range(counts[task])]
                    for task in TASKS
                }
                results["condition_means"][metric][mode][condition] = bootstrap_mean(per_task, rng)

        mode_diff = {
            task: [rating(task, "humorous", i, "raw", metric)
                   - rating(task, "neutral", i, "raw", metric) for i in range(counts[task])]
            for task in TASKS
        }
        results["paired_prompt_mode_differences"][metric] = bootstrap_mean(mode_diff, rng)

        results["paired_intervention_differences"][metric] = {}
        results["interaction_differences"][metric] = {}
        for condition in CONDITIONS[1:]:
            intervention = {
                mode: {
                    task: [rating(task, mode, i, condition, metric)
                           - rating(task, mode, i, "raw", metric)
                           for i in range(counts[task])]
                    for task in TASKS
                }
                for mode in MODES
            }
            results["paired_intervention_differences"][metric][condition] = {
                mode: bootstrap_mean(intervention[mode], rng) for mode in MODES
            }
            interaction = {
                task: [
                    (rating(task, "humorous", i, condition, metric)
                     - rating(task, "humorous", i, "raw", metric))
                    - (rating(task, "neutral", i, condition, metric)
                       - rating(task, "neutral", i, "raw", metric))
                    for i in range(counts[task])
                ] for task in TASKS
            }
            results["interaction_differences"][metric][condition] = bootstrap_mean(interaction, rng)

    OUT.write_text(json.dumps(results, indent=2))
    print("saved", OUT)
    for metric in METRICS:
        print(metric, "humorous-vs-neutral raw", results["paired_prompt_mode_differences"][metric])
        for condition, difference in results["paired_intervention_differences"][metric].items():
            print(metric, condition,
                  "humorous", difference["humorous"],
                  "neutral", difference["neutral"],
                  "interaction", results["interaction_differences"][metric][condition])


if __name__ == "__main__":
    main()
