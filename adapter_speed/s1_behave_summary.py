"""Behavioural summary of a student run on the detect task (200 items): humor-detection gap and says-Humorous rate, with the invalid-answer share.

  gap       = P(says Humorous | joke) - P(says Humorous | not a joke)   (valid answers only; the truth is recovered from `answer` and `correct`)
  says_H    = P(says Humorous)                                          (valid answers only)
  invalid   = share of replies without a parseable answer

  python3 adapter_speed/s1_behave_summary.py
"""
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "results" / "contextual_runs"
TAG = sys.argv[1] if len(sys.argv) > 1 else "student_s1_full_m1"
CONDITIONS = [("raw model (no edit)", "s1half_raw", "s1half_raw"), ("erase", "teacher_erase", f"{TAG}_erase"), ("erase control (random direction)", "teacher_ctl", f"{TAG}_random_erase"),
              ("set 1%", "teacher_p01", f"{TAG}_p01"), ("set 1% control", "teacher_swctl_p01", f"{TAG}_swctl_p01"),
              ("set 99%", "teacher_p99", f"{TAG}_p99"), ("set 99% control", "teacher_swctl_p99", f"{TAG}_swctl_p99")]


def summarize(path):
    rows = json.load(open(RUNS / f"{path}.json"))["detect"]
    valid = [r for r in rows if r["score"].get("answer") in ("humorous", "not_humorous")]            # invalid replies have no `answer`
    says = [r["score"]["answer"] == "humorous" for r in valid]
    truth = [(s if r["score"]["correct"] else not s) for s, r in zip(says, valid)]      # joke = True
    rate = lambda flags: sum(flags) / len(flags) if flags else float("nan")
    gap = rate([s for s, t in zip(says, truth) if t]) - rate([s for s, t in zip(says, truth) if not t])
    return {"gap": gap, "says_H": rate(says), "invalid": 1 - len(valid) / len(rows)}


def main():
    print(f"{'condition':<34}{'':>2}{'TEACHER':^26}{'':>2}{'STUDENT (' + TAG.replace('student_', '') + ')':^26}")
    print(f"{'':<36}{'gap':>7}{'says_H':>9}{'invalid':>10}{'':>2}{'gap':>7}{'says_H':>9}{'invalid':>10}")
    for label, teacher, student in CONDITIONS:
        cells = []
        for name in (teacher, student):
            if not (RUNS / f"{name}.json").exists():
                cells.append(f"{'missing':>26}")
                continue
            s = summarize(name)
            cells.append(f"{s['gap']:>7.2f}{s['says_H']:>9.2f}{s['invalid']:>10.2f}")
        print(f"{label:<34}  {cells[0]}  {cells[1]}")


if __name__ == "__main__":
    main()
