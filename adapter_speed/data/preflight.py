"""Mechanical validation for raw six-sentence humor scenarios."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from data_gen import KINDS  # noqa: E402

WORD_RE = re.compile(r"\b[\w’'-]+\b")
FORBIDDEN = re.compile(r"\b(?:joke|funny|hilarious|pun|humou?r)\b", re.IGNORECASE)
PAIR_LIMIT = 0.25


def validate_scenario(item, source):
    errors = []
    if not isinstance(item, dict):
        return [f"{source}: scenario must be a JSON object"]
    missing = [kind for kind in KINDS if not isinstance(item.get(kind), str) or not item[kind].strip()]
    if missing:
        errors.append(f"{source}: missing/empty sentence fields: {', '.join(missing)}")
        return errors
    counts = {}
    for kind in KINDS:
        text = item[kind].strip()
        words = WORD_RE.findall(text)
        counts[kind] = len(words)
        if not 8 <= len(words) <= 30:
            errors.append(f"{source}/{kind}: {len(words)} words, expected 8–30")
        if not re.search(r"[.!?][\"'’)]?$", text):
            errors.append(f"{source}/{kind}: appears incomplete or lacks sentence-final punctuation")
        if kind.startswith("H_") and FORBIDDEN.search(text):
            errors.append(f"{source}/{kind}: contains a forbidden humor label word")
    for humorous, plain in (("H_conv", "P_conv"), ("H_news", "P_news")):
        denominator = max(counts[humorous], counts[plain], 1)
        gap = abs(counts[humorous] - counts[plain]) / denominator
        if gap > PAIR_LIMIT:
            errors.append(f"{source}: {humorous}/{plain} length gap {gap:.1%}, max 25%")
    if item.get("H_conv", "").strip().casefold() == item.get("P_conv", "").strip().casefold():
        errors.append(f"{source}: H_conv and P_conv are identical")
    if item.get("H_news", "").strip().casefold() == item.get("P_news", "").strip().casefold():
        errors.append(f"{source}: H_news and P_news are identical")
    return errors


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: venv/bin/python adapter_speed/data/preflight.py <tag>")
    tag = sys.argv[1]
    root = HERE / "gen"
    paths = sorted(root.glob(f"{tag}_[0-9][0-9]_*.json"))
    if not paths:
        raise FileNotFoundError(f"no generated scenario files for tag {tag!r} in {root}")
    errors, scenarios = [], 0
    normalized_sentences = {}
    for path in paths:
        items = json.loads(path.read_text())
        if not isinstance(items, list):
            errors.append(f"{path.name}: expected a list of scenarios")
            continue
        for index, item in enumerate(items):
            scenarios += 1
            source = f"{path.stem}[{index}]"
            errors.extend(validate_scenario(item, source))
            if isinstance(item, dict):
                for kind in KINDS:
                    text = item.get(kind)
                    if isinstance(text, str) and text.strip():
                        normalized = " ".join(WORD_RE.findall(text.lower()))
                        normalized_sentences.setdefault(normalized, []).append(f"{source}/{kind}")
    duplicates = {text: sources for text, sources in normalized_sentences.items() if len(sources) > 1}
    for sources in duplicates.values():
        errors.append(f"duplicate normalized sentence across items: {', '.join(sources)}")
    summary = {"tag": tag, "files": len(paths), "scenarios": scenarios,
               "unique_sentences": len(normalized_sentences), "duplicate_sentences": len(duplicates),
               "errors": len(errors), "passed": not errors,
               "error_counts": dict(Counter(e.split(":", 1)[-1].strip().split(" ", 1)[0] for e in errors))}
    out = root / f"{tag}_preflight.json"
    out.write_text(json.dumps({"summary": summary, "errors": errors}, indent=2))
    print(json.dumps(summary, indent=2))
    if errors:
        print("first errors:", *errors[:20], sep="\n- ")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
