"""Performance on windows that carry REAL (naturally occurring) missingness in the unmodified test data.

A window is 'naturally degraded' if any 10 Hz stream has <100% valid samples, or the UWB/neck-temperature
history has fewer fixes than its nominal rate, or a minute-rate stream is absent.
Writes results/real_miss.csv (method, fold, subset, n, macro_f1).
"""
import os, glob, json
import numpy as np, pandas as pd, joblib
from paths import ROOT
from metrics import macro_f1
from feats import window_features

W = dict(np.load(os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
EXP = {"uwb": 8, "ntemp": 4}
deg = np.zeros(len(W["y"]), bool)
why = {}
for m in ["imu", "head", "baro"]:
    d = W[m + "_m"].mean(1) < 0.9; why[m] = d; deg |= d
for m in ["uwb", "ntemp"]:
    d = W[m + "_m"].sum(1) < EXP[m] - 1; why[m] = d; deg |= d
for m in ["ankle", "cbt", "thi"]:
    d = W[m + "_m"].sum(1) == 0; why[m] = d; deg |= d
print("degraded fraction", deg.mean().round(4), {k: round(float(v.mean()), 4) for k, v in why.items()})

rows = []
methods = sorted({m for m in {os.path.basename(r).rsplit("_f", 1)[0] for r in glob.glob(os.path.join(ROOT, "runs", "*_lf1.0_f*_s*"))} if "smoke" not in m})
for meth in methods + ["gbm"]:
    for f in range(10):
        sel = np.where(W["cow"] == f)[0]
        y = W["y"][sel]
        preds = []
        if meth == "gbm":
            g = os.path.join(ROOT, "runs", "gbm", f"gbm_f{f}.joblib")
            X = {k: v[sel] for k, v in W.items() if k not in ("cow", "end", "y")}
            preds.append(joblib.load(g).predict_proba(window_features(X)).argmax(1))
        else:
            for r in glob.glob(os.path.join(ROOT, "runs", f"{meth}_f{f}_s*", "test_clean.npz")):
                preds.append(np.load(r)["p"].argmax(1))
        for i, pr in enumerate(preds):
            for sub, msk in [("all", np.ones(len(sel), bool)), ("degraded", deg[sel]), ("complete", ~deg[sel])]:
                if msk.sum() < 50:
                    continue
                rows.append(dict(method=meth, fold=f, seed=i, subset=sub, n=int(msk.sum()), macro_f1=macro_f1(y[msk], pr[msk])))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "real_miss.csv"), index=False)
t = df.groupby(["method", "fold", "subset"]).macro_f1.mean().unstack().groupby("method").mean()
t["gap"] = t["complete"] - t["degraded"]
print(t.sort_values("degraded", ascending=False).round(3).to_string())
print(df[df.subset == "degraded"].groupby("fold").n.first().to_string())

