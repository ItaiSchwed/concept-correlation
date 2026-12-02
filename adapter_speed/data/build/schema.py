"""Prompt templates (6 per task), the answer-format spec, and gold schemas of the multi-task humor dataset.

A data point = one rendered prompt + the gold JSON (the model's expected reply WITHOUT the "reasoning" key, which the
prompt asks the model to write first) + metadata. The format spec is shared by all six templates of a task (DRY).
"""
MECHANISMS = ["wordplay", "incongruity", "irony", "observational", "self_deprecating", "dark", "satire", "deadpan"]
MECH_LIST = ", ".join(MECHANISMS)
STYLE = {  # produce: how the mechanism is phrased in the prompt
    "wordplay": "wordplay (a pun or double meaning)", "incongruity": "incongruity (an absurd or unexpected twist)",
    "irony": "irony or understatement", "observational": "observational humor (a relatable everyday truth)",
    "self_deprecating": "self-deprecating humor", "dark": "dark humor", "satire": "satire (parody of news or institutions)",
    "deadpan": "deadpan anti-humor",
}
GOAL = {"to_plain": "make it plain and factual, with no attempt at humor", "to_funny": "make it funny"}

_LEAD = 'Reply with exactly one JSON object and nothing else. Its first key is "reasoning" (1-3 sentences, 15-60 words), then '
FORMAT = {
    "detect": _LEAD + 'the key "label", which must be "humorous" or "not_humorous".',
    "compare": _LEAD + 'the key "funnier", which must be "A" or "B".',
    "locate": _LEAD + 'the key "span": the exact words copied from the text.',
    "produce": _LEAD + 'the key "text": your punchline.',
    "transform": _LEAD + 'the key "text": the rewritten text.',
    "explain": _LEAD + f'the keys "mechanism" (one of {MECH_LIST}, or "none"), "trigger" (the exact words copied from the item that '
                       'trigger the humor, or "" if there is none) and "explanation" (one or two sentences on why it is funny, or why it is not).',
}
GOLD_KEYS = {"detect": ["label"], "compare": ["funnier"], "locate": ["span"], "produce": ["text"], "transform": ["text"],
             "explain": ["mechanism", "trigger", "explanation"]}

TEMPLATES = {
    "detect": [
        'Is the following text written to be funny?\n\nText: "{text}"\n\n{format}',
        'You are rating texts for humor. Decide whether the text below is a deliberate attempt at humor (a joke, pun, witty or '
        'absurd remark) or a plain, sincere statement.\n\n"""{text}"""\n\n{format}',
        'Read this and say whether it is humorous or not humorous.\n{text}\n\n{format}',
        'Classify the intent of the passage between the markers.\n[BEGIN]\n{text}\n[END]\nIs the author trying to amuse the reader?\n\n{format}',
        'Task: humor detection.\nInput: {text}\nQuestion: does this text try to be funny, or is it just stating something?\n\n{format}',
        'A friend sent you this message:\n\n"{text}"\n\nWas it meant as a joke? Judge only by the wording.\n\n{format}',
    ],
    "compare": [
        'Which of the two texts is funnier?\n\nA: {text_a}\nB: {text_b}\n\n{format}',
        'Two versions of similar content are shown. Pick the one that is more humorous.\n\nVersion A: "{text_a}"\nVersion B: "{text_b}"\n\n{format}',
        'Compare these two texts for funniness and name the funnier one (A or B).\n\n(A) {text_a}\n(B) {text_b}\n\n{format}',
        'You are a comedy editor. Which text would get the bigger laugh?\n\nText A:\n{text_a}\n\nText B:\n{text_b}\n\n{format}',
        'Task: funnier-of-two.\nA = {text_a}\nB = {text_b}\nWhich one is funnier?\n\n{format}',
        'Read both texts. One is funnier than the other. Which one?\n\n1) A: {text_a}\n2) B: {text_b}\n\n{format}',
    ],
    "locate": [
        'The text below is meant to be funny. Copy the exact word or short phrase that makes it funny (for example the pun word, '
        'the word that was swapped in, or the pivot of the punchline).\n\nText: {text}\n\n{format}',
        'Find the humor trigger.\n"{text}"\nWhich words, copied exactly from the text, carry the joke?\n\n{format}',
        'Where is the joke? Point to the smallest span of this text that makes it funny. Copy it verbatim.\n\n{text}\n\n{format}',
        'Humor localization task. In the text below, identify the key word or phrase that creates the humor (a pun, an odd '
        'substitution, or the punchline pivot). Quote it exactly.\n\n[TEXT]\n{text}\n[/TEXT]\n\n{format}',
        'Someone wrote this to be funny:\n\n{text}\n\nWhich exact words are doing the work?\n\n{format}',
        'Extract the span that makes the following text humorous. Do not paraphrase; the span must appear in the text exactly as '
        'written.\n\nInput: {text}\n\n{format}',
    ],
    "produce": [
        'Complete this joke with a punchline.\n\nSetup: {setup}\n\nStyle: {style}. Use at most {max_words} words. Do not explain the joke.\n\n{format}',
        'Here is the setup of a joke:\n"{setup}"\nWrite the punchline. It should rely on {style} and be at most {max_words} words.\n\n{format}',
        'You are a stand-up writer. Finish the joke below in {max_words} words or fewer, in the style of {style}.\n\n{setup}\n\n{format}',
        'Joke setup: {setup}\nPunchline wanted ({style}, max {max_words} words):\n\n{format}',
        'Write the funny ending for this setup. Keep it under {max_words} words and make it {style}.\n\nSetup: "{setup}"\n\n{format}',
        'Give me a punchline for the following setup. Constraint: {style}; no more than {max_words} words; do not use the words '
        '"joke" or "funny".\n\n{setup}\n\n{format}',
    ],
    "transform": [
        'Rewrite the text below and {goal}. Keep these facts unchanged: {keep}.\n\nText: {text}\n\n{format}',
        'Text:\n"{text}"\n\nTask: rewrite it and {goal}. The rewrite must still mention: {keep}.\n\n{format}',
        'Rewrite the following sentence so that you {goal}, while preserving every one of these key facts: {keep}.\n\n{text}\n\n{format}',
        'You are a copy editor. Rewrite the original and {goal}. Facts to keep: {keep}. Keep the length similar.\n\n'
        '[ORIGINAL]\n{text}\n[/ORIGINAL]\n\n{format}',
        'Input: {text}\nGoal: rewrite and {goal}\nMust keep: {keep}\n\n{format}',
        'Please edit the sentence below: {goal}. Do not drop {keep}.\n\n{text}\n\n{format}',
    ],
    "explain": [
        'Explain the humor in the following material, or say it has none.\n\n{material}\n\n{format}',
        'Here is something that may or may not be a joke:\n\n{material}\n\nName the humor mechanism, point to the trigger words, '
        'and explain why it is funny (or why it is not).\n\n{format}',
        'Why is this funny? If it is not funny, say so.\n\n{material}\n\n{format}',
        'Humor analysis task.\n{material}\nIdentify the type of humor, quote the exact trigger, and give a short explanation.\n\n{format}',
        'You are a humor scholar. Analyse the item below: which mechanism produces the humor (if any), which exact words trigger it, '
        'and how does it work?\n\n[ITEM]\n{material}\n[/ITEM]\n\n{format}',
        'Read the following and explain what makes it amusing, or what is missing if it is not.\n\n{material}\n\n{format}',
    ],
}


def render(task, template_id, fields):
    """Rendered prompt of one data point. Field values are inserted verbatim (braces in them are safe)."""
    return TEMPLATES[task][template_id].format(format=FORMAT[task], **fields)


def explain_material(item):
    """The material block of an explain prompt: a cartoon scene plus caption, or a bare text."""
    if item.get("scene"):
        return f'Cartoon scene: {item["scene"]}\nCaption: "{item["caption"]}"'
    return f'Text: "{item["text"]}"'
