"""Step 6b: Arm20 feature tables -> windows.npz in the format train.py expects (one token per sensor).
log1p on the non-negative GNSS features, then z-score over all windows (label-free). cow = animal index 0..n-1 (sorted ids)."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os
import numpy as np, pandas as pd
D = RELIA_ROOT + r"\kits\arm20\raw"
SETS = {"a20c": ("Arm20c", {"cacc": ["mx", "my", "mz", "sx", "sy", "sz"], "gnss": ["DtWP", "speed", "error"]}),
        "a20e": ("Arm20e", {"eacc": ["mx", "my", "mz", "s1x", "s1y", "s1z", "s2x", "s2y", "s2z"], "gnss": ["DtWP", "speed", "error"]})}
for sub, (fn, MOD) in SETS.items():
    T = pd.read_csv(os.path.join(D, f"{fn}_Acc_GNSS_features.csv"))
    ids = np.sort(T.animal.unique())
    out = dict(y=T.label.values.astype(np.int64), cow=np.searchsorted(ids, T.animal.values).astype(np.int64),
               end=T.datapoint.values.astype(np.int64))
    for m, cols in MOD.items():
        x = T[cols].values.astype(np.float64)
        if m == "gnss":
            x = np.log1p(np.clip(x, 0, None))
        x = (x - x.mean(0)) / x.std(0)
        out[m] = x[:, None, :].astype(np.float32)
        out[m + "_m"] = np.ones((len(T), 1), np.float32)
        out[m + "_age"] = np.zeros((len(T), 1), np.float32)
    od = os.path.join(RELIA_ROOT + r"\IF_fusion\data", sub); os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, "windows.npz"), **out)
    print(sub, {k: v.shape for k, v in out.items()}, "animals", ids.tolist())
