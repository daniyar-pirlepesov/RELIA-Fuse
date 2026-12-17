"""Diagnose the conflict-adaptive gate: F1 of attention branch, Dempster branch, gated, and per-window oracle.
usage: DS=<ds> python diag_cadf.py <prefix> [scen ...]   (scen default: clean only)"""
import sys, glob, os, json
import numpy as np, torch
from sklearn.metrics import f1_score
import eval_scen as E
from baselines import make

prefix = sys.argv[1]; scen = sys.argv[2:]
rows = []
for r in sorted(glob.glob(os.path.join(E.RUNS, prefix + "_f*_s*"))):
    a = json.load(open(os.path.join(r, "summary.json")))
    net = make(a["variant"]).to("cuda").eval()
    net.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location="cuda"), strict=False)
    f = a["fold"]; y = E.W["y"][E.W["cow"] == f]
    for sc, sev, sd, X in E.test_sets(f, scen if scen else ["M2"]):
        if scen and sc == "clean":
            continue
        if sd not in (0,) and sc != "clean":
            continue
        P = {k: [] for k in ("A", "D", "F", "g", "H", "PM")}
        n = len(y)
        with torch.no_grad():
            for s in range(0, n, 1024):
                B = {k: torch.from_numpy(np.ascontiguousarray(v[s:s + 1024])).cuda() for k, v in X.items()}
                o = net(B)
                for k, kk in (("A", "aA"), ("D", "aD"), ("F", "alpha")):
                    P[k].append(o[kk].argmax(-1).cpu().numpy())
                P["g"].append(o["g"].cpu().numpy())
                pa = o["aA"] / o["aA"].sum(-1, keepdim=True); pd_ = o["aD"] / o["aD"].sum(-1, keepdim=True); g = o["g"][:, None]
                P["H"].append(torch.where(g > 0.5, pa, pd_).argmax(-1).cpu().numpy())
                P["PM"].append((g * pa + (1 - g) * pd_).argmax(-1).cpu().numpy())
        P = {k: np.concatenate(v) for k, v in P.items()}
        orc = np.where(P["A"] == y, P["A"], P["D"])
        mf = lambda p: f1_score(y, p, average="macro")
        rows.append((f, sc, sev, mf(P["A"]), mf(P["D"]), mf(P["F"]), mf(orc), mf(P["H"]), mf(P["PM"]), P["g"].mean(), (P["A"] != P["D"]).mean()))
import pandas as pd
d = pd.DataFrame(rows, columns=["fold", "sc", "sev", "att", "dem", "gated", "oracle", "hard", "pmix", "g_mean", "disagree"])
pd.set_option("display.width", 200)
print(d.groupby(["sc"])[["att", "dem", "gated", "oracle", "hard", "pmix", "g_mean", "disagree"]].mean().round(3).to_string())
