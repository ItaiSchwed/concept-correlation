"""Score a model reply against a data point of the multi-task humor benchmark (no LLM involved).

score(item, reply_text) -> dict. Fields: json_ok, schema_ok (exactly "reasoning" plus the gold keys), correct (task-specific),
and task details. Funniness of produced or rewritten text is NOT judged here (that needs the Luna judge).
"""
import json
import re

from text_utils import token_f1, words

BANNED = re.compile(r"\b(joke|jokes|funny|hilarious|pun|humor|humour|comedy|laugh\w*)\b", re.I)
GOLD_KEYS = {"detect": ["label"], "compare": ["funnier"], "locate": ["span"], "produce": ["text"], "transform": ["text"],
             "explain": ["mechanism", "trigger", "explanation"]}


def extract_json(text):
    """First balanced {...} object of the reply that parses as JSON, else None."""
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


def _text_of(reply, key):
    value = reply.get(key)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], str):
        value = value[0]  # a one-element list still carries the answer (schema_ok records that it is not a string)
    return value if isinstance(value, str) else ""


def score(item, reply_text):
    task, gold, meta = item["task"], item["gold"], item["meta"]
    reply = extract_json(reply_text)
    out = {"json_ok": reply is not None}
    if reply is None:
        return {**out, "schema_ok": False, "correct": False}
    out["schema_ok"] = set(reply) == {"reasoning", *GOLD_KEYS[task]} and all(isinstance(v, str) for v in reply.values())
    out["reasoning_words"] = len(words(_text_of(reply, "reasoning")))
    if task in ("detect", "compare"):
        key = GOLD_KEYS[task][0]
        out["answer"] = _text_of(reply, key)
        out["correct"] = out["answer"] == gold[key]
    elif task == "locate":
        span = _text_of(reply, "span")
        out["in_text"] = span.lower() in item["inputs"]["text"].lower() and bool(span)
        out["f1"] = round(token_f1(span, gold["span"]), 3) if span else 0.0
        out["exact"] = span.lower() == gold["span"].lower()
        out["contains_gold"] = bool(span) and gold["span"].lower() in span.lower()
        out["short_span"] = len(words(span)) <= max(3, 3 * len(words(gold["span"])))  # a whole-sentence answer does not locate anything
        out["correct"] = out["in_text"] and out["contains_gold"] and out["short_span"]
    elif task == "produce":
        text = _text_of(reply, "text")
        out["length_ok"] = 0 < len(words(text)) <= meta["max_words"]
        out["no_banned_words"] = not BANNED.search(text)
        out["f1_to_real_joke"] = round(token_f1(text, gold["text"]), 3) if text else 0.0
        out["copy_of_real_joke"] = out["f1_to_real_joke"] >= 0.8
        out["correct"] = out["length_ok"] and out["no_banned_words"]  # constraints only; funniness needs the judge
    elif task == "transform":
        text = _text_of(reply, "text")
        source = item["inputs"]["text"]
        lowered = text.lower()
        out["keep_coverage"] = round(sum(w.lower() in lowered for w in meta["keep_words"]) / len(meta["keep_words"]), 3)
        ratio = len(words(text)) / max(1, len(words(source)))
        out["length_ratio_ok"] = 0.6 <= ratio <= 1.4
        out["differs"] = bool(text.strip()) and text.strip().lower() != source.strip().lower()
        out["f1_to_reference"] = round(token_f1(text, gold["text"]), 3) if text else 0.0
        out["correct"] = out["keep_coverage"] >= 0.67 and out["length_ratio_ok"] and out["differs"]  # constraints only
    elif task == "explain":
        trigger = _text_of(reply, "trigger")
        out["mechanism_ok"] = _text_of(reply, "mechanism") == gold["mechanism"]
        if gold["trigger"]:
            out["trigger_ok"] = bool(trigger) and (trigger.lower() == gold["trigger"].lower() or token_f1(trigger, gold["trigger"]) >= 0.5)
        else:
            out["trigger_ok"] = trigger == ""
        out["trigger_in_text"] = trigger == "" or trigger.lower() in (item["inputs"].get("text") or item["inputs"].get("caption", "")).lower()
        out["explanation_words"] = len(words(_text_of(reply, "explanation")))
        out["correct"] = out["mechanism_ok"]
    return out
