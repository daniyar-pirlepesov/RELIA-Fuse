"""Historical summary of scen_*.csv files: clean, robustness (M1-M5), M6, ECE (corrupted), and RELIA-Fuse-H minus method with
Holm over the methods given. It does not report Gain@90: the paper's endpoint is computed by gain90_tests.py."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from paths import ROOT

DS = os.environ.get("DS", "mmcows")
RD = os.path.join(ROOT, "results" if DS == "mmcows" else "results_" + {"ufro": "uf"}[DS])
TR = ["M1", "M2", "M3", "M4", "M5"]
M = sys.argv[1:]
ref = M[0]
out, per = {}, {}
for m in M:
    f = os.path.join(RD, f"scen_{m}.csv") if m != "gbm" else os.path.join(RD, "scen_gbm.csv")
    d = pd.read_csv(f)
    cl = d[d.scenario == "clean"]
    co = d[d.scenario.isin(TR)]
    m6 = d[d.scenario == "M6"]
    rob_f = co.groupby("fold").macro_f1.mean()
    per[m] = rob_f
    out[m] = dict(clean=cl.macro_f1.mean(), rob=rob_f.mean(), m6=m6.macro_f1.mean(), ece=co.ece.mean())
R = pd.DataFrame(out).T
ps = {}
for m in M[1:]:
    k = per[ref].index.intersection(per[m].index)
    dd = per[ref][k] - per[m][k]
    ps[m] = (dd.mean(), int((dd > 0).sum()), len(k), wilcoxon(dd).pvalue)
order = sorted(ps, key=lambda m: ps[m][3]); n = len(order); adj = {}; run = 0
for i, m in enumerate(order):
    run = max(run, min(1, (n - i) * ps[m][3])); adj[m] = run
R["delta"] = [np.nan] + [ps[m][0] for m in M[1:]]
R["wins"] = [""] + [f"{ps[m][1]}/{ps[m][2]}" for m in M[1:]]
R["p_holm"] = [np.nan] + [adj[m] for m in M[1:]]
pd.set_option("display.width", 200)
print(R.round(3).to_string())
