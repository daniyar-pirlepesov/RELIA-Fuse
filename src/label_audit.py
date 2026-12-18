"""Label audit. label_index (data.py) keeps a window when >= 5 of its 10 seconds are labelled and takes
the argmax of the class counts (ties -> lowest class id), so 4/3/3 or 2/2/1 windows are admitted.

For every window of the clean labelled set (stride 10 s, same end times) this recomputes: labelled seconds, the
winning-class seconds, whether the maximum is tied, class, cow. A STRICT set keeps windows whose winning class covers
>= 5 s and is not tied. Writes results/label_audit_windows.csv (per window), label_audit_summary.csv, label_audit_by_class.csv,
label_audit_by_cow.csv and data/strict_keep.npy (boolean over the clean windows, used by train.py --keep)."""
import os
import numpy as np, pandas as pd
from data import ROOT, COWS, LABEL_DAY, WIN_S, WINDOWS, CLASS_NAMES, load_day

z = np.load(WINDOWS)
cow, end, y = z["cow"], z["end"], z["y"]
rows = []
for ci, c in enumerate(COWS):
    lab = load_day(c, LABEL_DAY)["labels"]
    for i in np.flatnonzero(cow == ci):
        seg = lab[end[i] - WIN_S:end[i]]
        seg = seg[seg > 0]
        v = np.bincount(seg, minlength=8)[1:]
        top = v.max()
        rows.append(dict(i=int(i), cow=c, end=int(end[i]), y=int(y[i]), cls=CLASS_NAMES[y[i]], labelled_s=int(len(seg)),
                         win_s=int(top), tie=bool((v == top).sum() > 1), y_check=int(v.argmax())))
D = pd.DataFrame(rows)
assert (D.y == D.y_check).all(), "window labels do not match the recomputed argmax"
D["strict"] = (D.win_s >= 5) & ~D.tie
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True); os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
keep = np.zeros(len(y), bool); keep[D.i.values] = D.strict.values
np.save(os.path.join(ROOT, "data", "strict_keep.npy"), keep)
D.to_csv(os.path.join(ROOT, "results", "label_audit_windows.csv"), index=False)
S = []
S.append(("all windows", len(D)))
for s in range(1, 11):
    S.append((f"winning class = {s} s", int((D.win_s == s).sum())))
S.append(("tied maximum", int(D.tie.sum())))
S.append(("strict set (win >= 5 s, no tie)", int(D.strict.sum())))
S.append(("windows removed by strict rule", int((~D.strict).sum())))
S.append(("percent removed", round(100 * (~D.strict).mean(), 3)))
pd.DataFrame(S, columns=["item", "value"]).to_csv(os.path.join(ROOT, "results", "label_audit_summary.csv"), index=False)
by = D.groupby("cls").agg(n=("i", "size"), removed=("strict", lambda s: int((~s).sum())), ties=("tie", "sum"))
by["pct_removed"] = (100 * by.removed / by.n).round(2)
by.to_csv(os.path.join(ROOT, "results", "label_audit_by_class.csv"))
bc = D.groupby("cow").agg(n=("i", "size"), removed=("strict", lambda s: int((~s).sum())), ties=("tie", "sum"))
bc["pct_removed"] = (100 * bc.removed / bc.n).round(2)
bc.to_csv(os.path.join(ROOT, "results", "label_audit_by_cow.csv"))
print(pd.DataFrame(S, columns=["item", "value"]).to_string(index=False)); print(by); print(bc)
