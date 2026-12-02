"""Script validation of one model response per task (design: DESIGN_MULTITASK.md). No LLM involved.

validate(task, text, item) -> dict with json_ok, schema_ok, the task's script checks, answer_ok (where gold exists)
and reasoning_words. Judge-only questions (is the produced text funny?) are NOT answered here.
"""
import json
import re

MECHANISMS = ["wordplay", "incongruity", "irony", "observational", "self_deprecating", "dark", "satire", "deadpan"]
BANNED = ("joke", "funny", "hilarious", "pun", "humor")


def extract_json(text):
    """First balanced {...} object in the text, else None."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def token_f1(a, b):
    a, b = words(a), words(b)
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    if not common:
        return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def jaccard(a, b):
    a, b = set(words(a)), set(words(b))
    return len(a & b) / max(1, len(a | b))


def check_text_answer(task, answer, item):
    text = answer.get("text", "") if isinstance(answer, dict) else ""
    out = {"text_present": bool(text.strip())}
    lowered = text.lower()
    out["no_banned_words"] = not any(re.search(rf"\b{w}\b", lowered) for w in BANNED)
    if task == "produce":
        out["length_ok"] = item["min_words"] <= len(words(text)) <= item["max_words"]
        out["not_a_copy"] = jaccard(text, item["card_punchline"]) < 0.5
    else:  # transform
        ratio = len(words(text)) / max(1, len(words(item["input"])))
        out["entities_kept"] = all(e.lower() in lowered for e in item["entities"])
        out["length_ratio_ok"] = 0.6 <= ratio <= 1.4
        out["differs"] = text.strip().lower() != item["input"].strip().lower()
    out["constraints_ok"] = all(out.values())
    return out


def validate(task, text, item):
    obj = extract_json(text)
    result = {"json_ok": obj is not None}
    if obj is None:
        return result
    answer, reasoning = obj.get("answer"), obj.get("reasoning", "")
    result["schema_ok"] = set(obj) == {"reasoning", "answer"} and isinstance(reasoning, str)
    result["reasoning_words"] = len(words(reasoning))
    if task == "detect":
        result["answer_ok"] = answer == item["gold"]
    elif task == "compare":
        result["answer_ok"] = answer == item["gold"]
    elif task == "locate":
        result["substring_ok"] = isinstance(answer, str) and answer.lower() in item["input"].lower()
        result["answer_ok"] = isinstance(answer, str) and token_f1(answer, item["gold"]) >= 0.8
    elif task in ("produce", "transform"):
        result.update(check_text_answer(task, answer, item))
    elif task == "explain":
        ok_shape = isinstance(answer, dict) and answer.get("mechanism") in MECHANISMS + ["none"]
        result["schema_ok"] = result["schema_ok"] and bool(ok_shape)
        if ok_shape:
            trigger = answer.get("trigger", "")
            result["trigger_substring_ok"] = trigger == "" or trigger.lower() in item["input"].lower()
            result["mechanism_ok"] = answer["mechanism"] == item["gold_mechanism"]
            result["trigger_ok"] = trigger.lower() == item["gold_trigger"].lower() if item["gold_trigger"] else trigger == ""
            result["explanation_long_enough"] = result["reasoning_words"] >= 25
            result["answer_ok"] = result["mechanism_ok"] and result["trigger_ok"]
    return result
