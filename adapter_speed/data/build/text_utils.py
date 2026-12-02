"""Small helpers shared by the dataset builders."""
import json
import re
from pathlib import Path


def squash(text):
    """Collapse whitespace: the Luna CLI hard-wraps long strings with newlines."""
    return re.sub(r"\s+", " ", text).strip()


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def token_f1(a, b):
    a, b = words(a), words(b)
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return 2 * precision * recall / (precision + recall)


def squash_tree(value):
    """squash() every string inside a JSON-like value."""
    if isinstance(value, str):
        return squash(value)
    if isinstance(value, list):
        return [squash_tree(v) for v in value]
    if isinstance(value, dict):
        return {k: squash_tree(v) for k, v in value.items()}
    return value


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, indent=1):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=indent))
