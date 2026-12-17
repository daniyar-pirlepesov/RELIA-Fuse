"""Stage 2: normalisation stats + clean labelled windows for 25 July (C01-C10).

Writes data/cache/norm.npz and data/windows/labelled_s{stride}.npz with every
window field stacked, plus arrays cow, end, y.
"""
import os, sys, time
import numpy as np
from data import (CACHE, ROOT, COWS, LABEL_DAY, compute_norm, save_norm, load_norm,
                  label_index, load_day, DayView, stack, CLASS_NAMES)

stride = int(sys.argv[1]) if len(sys.argv) > 1 else 10
t = time.time()
if not os.path.exists(os.path.join(CACHE, "norm.npz")):
    save_norm(compute_norm())
st = load_norm()
print("norm", round(time.time() - t), "s", flush=True)

idx = label_index(stride=stride)
print("windows", len(idx), "class counts", dict(zip(CLASS_NAMES, np.bincount(idx[:, 2], minlength=7))), flush=True)
parts = []
for ci, c in enumerate(COWS):
    dv = DayView(load_day(c, LABEL_DAY, mmap=False), st)
    sel = idx[idx[:, 0] == ci]
    parts.append(stack([dv.window(int(e)) for e in sel[:, 1]]))
    print(c, len(sel), flush=True)
W = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
W.update(cow=idx[:, 0], end=idx[:, 1], y=idx[:, 2])
os.makedirs(os.path.join(ROOT, "data", "windows"), exist_ok=True)
np.savez(os.path.join(ROOT, "data", "windows", f"labelled_s{stride}.npz"), **W)
print("saved", {k: v.shape for k, v in W.items()}, round(time.time() - t), "s")
