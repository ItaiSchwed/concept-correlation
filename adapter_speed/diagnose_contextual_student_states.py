"""Check student-vs-teacher predictions on actual frozen-model token states."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_student as cs
import multitask_erase as mt
from multitask_prompts import anatomy

BATCH = 2
SAMPLE = 8


def main():
    mt.seed_all()
    blob, teacher = cs.load_teacher()
    layout = mt.load_layout(blob)
    model, tok = mt.load_model("left", mt.FP32)
    dev = model.device
    ckpt = torch.load(cs.STUDENT("state"), map_location="cpu", weights_only=False)
    student = cs.Student("state", cs.init_dictionary(teacher)).cpu()
    student.load_state_dict(ckpt["student"])
    student.eval()
    rows = [json.loads(line) for line in open(mt.FIT / "fit_prompts.jsonl")]
    rows = [r for r in rows if str(r["template_id"]) != cs.HELD_OUT_TEMPLATE]
    random.Random(123).shuffle(rows)
    rows = rows[:48]
    spans = anatomy(tok, rows)
    slotter, captured, selected, handles = mt.RegionSlotter(layout, strict=False), {}, {}, []
    for layer in range(cs.N_LAYERS):
        def hook(module, args, output, layer=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            rr, cc = selected[layer]
            captured[layer] = hidden[rr, cc].detach().float().cpu()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    stats = {k: [] for k in ("cos", "center_rel", "t01_abs_ratio", "t99_abs_ratio", "erase_edit_rel", "p01_edit_rel", "p99_edit_rel", "erase_error", "switch_error")}
    try:
        order = sorted(range(len(rows)), key=lambda i: spans[i][0])
        for start in range(0, len(order), BATCH):
            ids = order[start:start+BATCH]
            batch = [rows[i] for i in ids]
            bspan = [spans[i] for i in ids]
            enc = tok([mt.chat_text(tok, r["prompt"]) for r in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(dev)
            mask = enc["attention_mask"].bool()
            slotter.set_batch(batch, bspan, dev)
            rr, cc = mask.nonzero(as_tuple=True)
            slots = slotter(mask)[rr, cc]
            ends = mask.long().sum(1, keepdim=True)-1-(mask.long().cumsum(1)-1).clamp(min=0)
            ends = ends[rr,cc]
            for layer in range(cs.N_LAYERS):
                use = teacher[layer]["usable"][slots.cpu().clamp(max=teacher[layer]["usable"].numel()-1)].to(dev) & (slots != layout.null)
                idx = use.nonzero().flatten()
                if len(idx) > SAMPLE:
                    idx = idx[torch.randperm(len(idx), device=dev)[:SAMPLE]]
                selected[layer] = (rr[idx], cc[idx])
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1)-1).clamp(min=0), use_cache=False)
            for layer in range(cs.N_LAYERS):
                rr0, cc0 = selected[layer]
                if not len(rr0):
                    continue
                x = captured[layer]
                s = slotter(mask)[rr0,cc0].cpu()
                # selected token offsets are recomputed from the captured padded positions
                pos = (mask.long().cumsum(1)-1).clamp(min=0)
                from_end = (mask.long().sum(1,keepdim=True)-1-pos)[rr0,cc0].cpu()
                d_s,c_s,a_s,b_s = student(x, torch.full((len(x),),layer), from_end)
                t = teacher[layer]
                d_t,c_t,a_t,b_t = (t[k][s] for k in ("direction","center","t01","t99"))
                cos=(d_s*d_t).sum(-1)
                z_s=((x-c_s)*d_s).sum(-1); z_t=((x-c_t)*d_t).sum(-1)
                def rel_edit(d,c,zstar):
                    z=((x-c)*d).sum(-1)
                    return ((z-zstar).abs() / x.norm(dim=-1).clamp_min(1e-6))
                stats["cos"].append(cos.cpu())
                stats["center_rel"].append(((c_s-c_t).norm(dim=-1)/c_t.norm(dim=-1).clamp_min(1e-6)).cpu())
                stats["t01_abs_ratio"].append((a_s.abs()/a_t.abs().clamp_min(1e-4)).cpu())
                stats["t99_abs_ratio"].append((b_s.abs()/b_t.abs().clamp_min(1e-4)).cpu())
                stats["erase_edit_rel"].append((rel_edit(d_s,c_s,torch.zeros_like(z_s))/rel_edit(d_t,c_t,torch.zeros_like(z_t)).clamp_min(1e-6)).cpu())
                stats["p01_edit_rel"].append((rel_edit(d_s,c_s,a_s)/rel_edit(d_t,c_t,a_t).clamp_min(1e-6)).cpu())
                stats["p99_edit_rel"].append((rel_edit(d_s,c_s,b_s)/rel_edit(d_t,c_t,b_t).clamp_min(1e-6)).cpu())
                stats["erase_error"].append((((z_s.unsqueeze(-1)*d_s-z_t.unsqueeze(-1)*d_t).norm(dim=-1))/(z_t.abs()+1e-6)).cpu())
                stats["switch_error"].append((((((z_s-a_s).unsqueeze(-1)*d_s)-((z_t-a_t).unsqueeze(-1)*d_t)).norm(dim=-1))/( (z_t-a_t).abs()+1e-6)).cpu())
            if start % 60 == 0:
                print("prompt batches",start,"/",len(rows),flush=True)
    finally:
        for h in handles: h.remove()
    for key, vals in stats.items():
        x=torch.cat(vals).detach().numpy(); x=x[np.isfinite(x)]
        print(key,"n",len(x),"median",round(float(np.median(x)),3),"q90",round(float(np.quantile(x,.9)),3),"q99",round(float(np.quantile(x,.99)),3),"max",round(float(np.max(x)),3),flush=True)


if __name__ == "__main__":
    main()
