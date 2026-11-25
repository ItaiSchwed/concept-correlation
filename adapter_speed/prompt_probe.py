"""Small prompt-format probe for SmolLM3. Runs 32 fixed test cases through alternatives."""
import torch
from eval_humor import MODELS, fixed_test_split, extract_label, load_model, SYSTEM


def main():
    tokenizer, model = load_model(MODELS["smollm3"], torch.bfloat16)
    sentences, labels = fixed_test_split()
    cases = sentences[:32]
    variants = {
        "system current, no_think": lambda s: [
            {"role":"system", "content":"/no_think\n" + SYSTEM},
            {"role":"user", "content":s+" Annotation: "}],
        "user only instruction": lambda s: [{"role":"user", "content":SYSTEM+"\n\nSentence: "+s+"\nAnswer:"}],
        "system current default": lambda s: [
            {"role":"system", "content":SYSTEM},
            {"role":"user", "content":s+" Annotation: "}],
    }
    for name, make in variants.items():
        prompts=[]
        for s in cases:
            messages=make(s)
            try:
                p=tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False if "no_think" in name else True)
            except TypeError:
                p=tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(p)
        batch=tokenizer(prompts, padding=True, return_tensors='pt').to('mps')
        with torch.inference_mode():
            out=model.generate(**batch, max_new_tokens=16, do_sample=False,
                               pad_token_id=tokenizer.pad_token_id,
                               eos_token_id=tokenizer.eos_token_id)
        texts=tokenizer.batch_decode(out[:, batch['input_ids'].shape[1]:], skip_special_tokens=True)
        preds=[extract_label(x) for x in texts]
        print(f"\n{name}: valid={sum(p>=0 for p in preds)}/{len(preds)}")
        for i in range(8): print(i, repr(texts[i][:100]), "=>", preds[i], "gold", int(labels[i]))
    del model
    torch.mps.empty_cache()

if __name__=='__main__': main()
