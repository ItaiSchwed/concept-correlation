"""Offline diagnostics for the trained Step 9 student; no base model load."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_student as cs


def summarize(name, x):
    x = x.detach().float().cpu().numpy().ravel()
    x = x[np.isfinite(x)]
    return f"{name}: q01={np.quantile(x,.01):.3g} med={np.median(x):.3g} q99={np.quantile(x,.99):.3g} maxabs={np.max(np.abs(x)):.3g}"


def main():
    _, teacher = cs.load_teacher()
    dictionary = cs.init_dictionary(teacher)
    checkpoint = torch.load(cs.STUDENT("state"), map_location="cpu", weights_only=False)
    model = cs.Student("state", dictionary)
    model.load_state_dict(checkpoint["student"])
    model.eval()
    pred = {k: [] for k in ("cos", "center_err", "t01_pred", "t01_teacher", "t99_pred", "t99_teacher", "p01_edit", "p99_edit")}
    layer_rows = []
    with torch.inference_mode():
        for layer in range(cs.N_LAYERS):
            t = teacher[layer]
            use = t["usable"].bool()
            x = t["center"][use]
            n = len(x)
            if not n:
                continue
            d, c, t01, t99 = model(x, torch.full((n,), layer), torch.zeros(n))
            td, tc, tt01, tt99 = (t[key][use] for key in ("direction", "center", "t01", "t99"))
            cos = (d * td).sum(-1)
            center_err = (c - tc).norm(dim=-1) / tc.norm(dim=-1).clamp_min(1e-6)
            # Coordinate the student would edit when its input state is at its predicted centre.
            p01_edit, p99_edit = t01.abs(), t99.abs()
            for key, val in (("cos", cos), ("center_err", center_err), ("t01_pred", t01), ("t01_teacher", tt01),
                             ("t99_pred", t99), ("t99_teacher", tt99), ("p01_edit", p01_edit), ("p99_edit", p99_edit)):
                pred[key].append(val.cpu())
            layer_rows.append((layer, n, float(cos.mean()), float((cos < 0).float().mean()),
                               float(t01.abs().median()), float(tt01.abs().median()),
                               float(t01.abs().quantile(.99)), float(tt01.abs().quantile(.99)),
                               float(t99.abs().median()), float(tt99.abs().median())))
    for key, vals in pred.items():
        print(summarize(key, torch.cat(vals)))
    print("layer,n,cos_mean,cos_negative,p01_student_median,p01_teacher_median,p01_student_q99,p01_teacher_q99,p99_student_median,p99_teacher_median")
    for row in layer_rows:
        print(",".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in row))


if __name__ == "__main__":
    main()
