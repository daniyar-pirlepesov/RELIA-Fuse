"""Conflict-adaptive gate fitted on the validation unit (no test data, no silent faults).

For each trained cadf run (fold f): the network is frozen. On the validation unit v=(f+1)%N, clean windows and the
training-type corruptions (M2, M4, M5 where available; M1, M3 too on MmCows) give label-free gate inputs (modality
vacuities, presence, pairwise Dempster conflicts, total conflict, branch conflict and vacuities). A logistic
regression predicts, on windows where the two branches disagree, whether the attention branch is right. At test time
the opinions are mixed with the predicted probability g:  b = g bA + (1-g) bD,  u = g uA + (1-g) uD.

usage: DS=<ds> [KEEP=..] python posthoc_gate.py <prefix> [scen ...]   -> RES/scen_<prefix>pg.csv (+ A-only, D-only rows)
"""
import os, sys, glob, json
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import eval_scen as E
from metrics import all_metrics
from baselines import make
from model import K, DS

prefix = sys.argv[1]
TEST_SC = sys.argv[2:] or list(E.SCEN)
FIT_SC = [s for s in E.SCEN if s != "M6"]


def run_net(net, X):
    out = {k: [] for k in ("aA", "aD", "g_in")}
    from model import MODS
    n = len(X[MODS[0]])
    with torch.no_grad():
        for s in range(0, n, 1024):
            B = {k: torch.from_numpy(np.ascontiguousarray(v[s:s + 1024])).cuda() for k, v in X.items()}
            o = net(B)
            for k in out:
                out[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def mix(o, g):
    def op(a):
        S = a.sum(-1, keepdims=True); return (a - 1) / S, K / S
    bA, uA = op(o["aA"]); bD, uD = op(o["aD"]); g = g[:, None]
    b = g * bA + (1 - g) * bD; u = g * uA + (1 - g) * uD
    a = b * (K / np.clip(u, 1e-6, None)) + 1
    return a / a.sum(-1, keepdims=True), K / a.sum(-1)


rows = []
for r in sorted(glob.glob(os.path.join(E.RUNS, prefix + "_f*_s*"))):
    a = json.load(open(os.path.join(r, "summary.json")))
    net = make(a["variant"]).cuda().eval()
    net.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location="cuda"), strict=False)
    f, ms = a["fold"], a["seed"]; v = (f + 1) % E.NG
    Xf, Yf = [], []
    yv = E.W["y"][E.W["cow"] == v]
    for sc, sev, sd, X in E.test_sets(v, FIT_SC):
        if sd != 0:
            continue
        o = run_net(net, X)
        cA = o["aA"].argmax(1) == yv; cD = o["aD"].argmax(1) == yv; m = cA != cD
        Xf.append(o["g_in"][m]); Yf.append(cA[m])
    Xf, Yf = np.concatenate(Xf), np.concatenate(Yf)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)) if len(np.unique(Yf)) > 1 else None
    if clf is not None:
        clf.fit(Xf, Yf)
    y = E.W["y"][E.W["cow"] == f]
    for sc, sev, sd, X in E.test_sets(f, TEST_SC):
        o = run_net(net, X)
        g = clf.predict_proba(o["g_in"])[:, 1] if clf is not None else np.full(len(y), float(Yf.mean() if len(Yf) else 0.5))
        for name, gg in ((prefix + "pg", g), (prefix + "A", np.ones_like(g)), (prefix + "D", np.zeros_like(g))):
            p, u = mix(o, gg)
            met = all_metrics(p, y, u)
            rows.append(dict(method=name, fold=f, model_seed=ms, scenario=sc, severity=sev, seed=sd, macro_f1=met["macro_f1"],
                             bacc=met["bacc"], ece=met["ece"], nll=met["nll"], rc90=met["rc"][0.9], rc70=met["rc"][0.7],
                             g_mean=float(gg.mean())))
    print(prefix, f, "fitted on", len(Yf), "disagreements; clean", [round(x["macro_f1"], 3) for x in rows if x["fold"] == f and x["scenario"] == "clean"], flush=True)
df = pd.DataFrame(rows)
os.makedirs(E.RES, exist_ok=True)
df.to_csv(os.path.join(E.RES, f"pg_{prefix}.csv"), index=False)
t = df.groupby(["method", "scenario"]).macro_f1.mean().unstack()
print(t.round(3).to_string())
