"""Window pairs from unlabelled days (all full days except 25 July) for pre-training.
Pair = windows ending at t and t + 5 s (overlapping, same cow) for temporal InfoNCE.
Writes data/windows/unlabelled_pairs.npz (float16)."""
import os
import numpy as np
from data import ROOT, COWS, FULL_DAYS, LABEL_DAY, load_day, load_norm, DayView, stack

N_PER = 1000
st = load_norm()
rng = np.random.default_rng(0)
A, B = [], []
for c in COWS:
    for d in FULL_DAYS:
        if d == LABEL_DAY:
            continue
        dv = DayView(load_day(c, d, mmap=False), st)
        ends = rng.integers(300, 86400 - 5, N_PER)
        A.append(stack([dv.window(int(e)) for e in ends]))
        B.append(stack([dv.window(int(e) + 5) for e in ends]))
        del dv
        print(c, d, flush=True)
out = {}
for k in A[0]:
    x = np.concatenate([p[k] for p in A]); y = np.concatenate([p[k] for p in B])
    f = (lambda v: v.astype(np.float16) if v.dtype == np.float32 else v)
    out["a_" + k], out["b_" + k] = f(x), f(y)
np.savez(os.path.join(ROOT, "data", "windows", "unlabelled_pairs.npz"), **out)
print("done", out["a_imu"].shape)
