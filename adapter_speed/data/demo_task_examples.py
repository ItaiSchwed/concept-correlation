"""Demo of the six tasks of DESIGN_MULTITASK.md: build one prompt per task from card c0007 (one-shot example from a
different card), run raw SmolLM3 (float32, greedy), validate with validate_response.py, save everything.

  venv/bin/python -u adapter_speed/data/demo_task_examples.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402
from validate_response import validate  # noqa: E402

OUT = HERE.parent / "results" / "data_demo_examples.json"
MAX_NEW_TOKENS = 200
FORMAT = ('Answer with ONE JSON object and nothing else: {"reasoning": "<1-3 sentences, 15-60 words>", "answer": ...}. '
          "Write the reasoning first. The form of answer is given by the task.")

# card c0007 (test items) and a different card (one-shot examples)
FUNNY = "Why did the spreadsheet get promoted? It had a talent for making formulas excel."
PLAIN = "The spreadsheet got promoted to the team's main reporting tool because its formulas were reliable."
LITERAL = "Why did the spreadsheet get promoted? Because its formulas were accurate and it met every deadline."
B_FUNNY = "Why can't a bicycle stand up by itself? It is two tired."
B_PLAIN = "A bicycle cannot stand up by itself because it has only two wheels and needs support."

TASKS = {
    "detect": {
        "rule": 'Task: decide whether the text is written to be funny. answer is "humorous" or "not_humorous".',
        "example_in": f"Text: {B_PLAIN}",
        "example_out": {"reasoning": "It states a plain physical fact about balance and has no twist, double meaning or surprise.",
                        "answer": "not_humorous"},
        "input": f"Text: {LITERAL}",
        "item": {"gold": "not_humorous"}},
    "compare": {
        "rule": 'Task: A and B tell the same story. answer is "A" or "B" for the funnier text.',
        "example_in": f"A: {B_FUNNY}\nB: {B_PLAIN}",
        "example_out": {"reasoning": "A turns 'two tired' into a pun on 'too tired', while B only explains the balance fact.",
                        "answer": "A"},
        "input": f"A: {PLAIN}\nB: {FUNNY}",
        "item": {"gold": "B"}},
    "locate": {
        "rule": "Task: copy, exactly as written, the words that make the text funny (the punchline). answer is that string.",
        "example_in": f"Text: {B_FUNNY}",
        "example_out": {"reasoning": "The humor comes from the answer, where 'two tired' sounds like 'too tired'.",
                        "answer": "It is two tired."},
        "input": f"Text: {FUNNY}",
        "item": {"input": FUNNY, "gold": "It had a talent for making formulas excel."}},
    "produce": {
        "rule": 'Task: write the requested text. answer is {"text": "<your text>"}.',
        "example_in": 'Write a one-sentence punchline for this setup using wordplay: "Why did the scarecrow get a raise?" '
                      "5-20 words. Do not use the words joke, funny or pun.",
        "example_out": {"reasoning": "'Outstanding in his field' means both excellent and standing in a field, which suits a scarecrow.",
                        "answer": {"text": "He was outstanding in his field."}},
        "input": 'Write a one-sentence punchline for this setup using wordplay: "Why did the spreadsheet get promoted?" '
                 "5-20 words. Do not use the words joke, funny or pun.",
        "item": {"min_words": 5, "max_words": 20, "card_punchline": "It had a talent for making formulas excel."}},
    "transform": {
        "rule": 'Task: rewrite the text as requested and keep every listed fact. answer is {"text": "<rewrite>"}.',
        "example_in": f"Rewrite so it is plain and factual. Keep these facts: bicycle, stand.\nText: {B_FUNNY}",
        "example_out": {"reasoning": "I removed the sound-alike twist and stated the balance fact directly.",
                        "answer": {"text": "A bicycle cannot stand up by itself because it has only two wheels."}},
        "input": f"Rewrite so it is plain and factual. Keep these facts: spreadsheet, promoted.\nText: {FUNNY}",
        "item": {"input": FUNNY, "entities": ["spreadsheet", "promoted"]}},
    "explain": {
        "rule": ('Task: say why the text is funny, or why it is not. answer is {"mechanism": one of wordplay, incongruity, '
                 'irony, observational, self_deprecating, dark, satire, deadpan, none, "trigger": "<exact words that cause '
                 'the effect, or empty>"}. The reasoning must explain in at least 25 words.'),
        "example_in": f"Text: {B_FUNNY}",
        "example_out": {"reasoning": "The answer says 'two tired', which sounds like 'too tired'. The setup asks about balance, "
                                      "so the listener first hears a physical reason and then notices the sound-alike phrase, "
                                      "and that double reading is the joke.",
                        "answer": {"mechanism": "wordplay", "trigger": "two tired"}},
        "input": f"Text: {FUNNY}",
        "item": {"input": FUNNY, "gold_mechanism": "wordplay", "gold_trigger": "excel"}},
}


def main():
    seed_all()
    model, tok = load_model("left", FP32)
    results = {}
    for name, task in TASKS.items():
        system = f"/no_think\n{FORMAT}\n{task['rule']}"
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": task["example_in"]},
                    {"role": "assistant", "content": json.dumps(task["example_out"])},
                    {"role": "user", "content": task["input"]}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        results[name] = {"input": task["input"], "model_output": text, "new_tokens": int(out.shape[1] - enc["input_ids"].shape[1]),
                         "checks": validate(name, text, task["item"])}
        print(f"\n=== {name} ({results[name]['new_tokens']} tokens)\n{text}\n{results[name]['checks']}", flush=True)
    OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
