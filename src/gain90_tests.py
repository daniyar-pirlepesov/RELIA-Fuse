"""(1) Gain@90 (macro-F1 at 90% coverage minus macro-F1 at full coverage, averaged over M1-M5) of a reference method
versus every other method, under both class-set rules (full class set = rc90, kept-subset class set = rc90_subset),
paired Wilcoxon over cows with Holm correction; (2) learned GRU-D input-decay parameters of runs_repaired/grud_*.

usage: python gain90_tests.py <ref_method> <metrics.csv> [<metrics.csv> ...]
  e.g. python gain90_tests.py relia3 ../results/evalA_metrics.csv ../results/evalC_metrics.csv ../results/evalGBM_metrics.csv
writes results/T1_gain90_tests.csv and results/grud_learned_decay.csv
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from paths import ROOT

R = os.path.join(ROOT, "results")
ref = sys.argv[1]
d = pd.concat([pd.read_csv(f) for f in sys.argv[2:]])
d = d[d.scenario.isin(["M1", "M2", "M3", "M4", "M5"])]
out = []
for rule, col in (("subset_class_set", "rc90_subset"), ("full_class_set", "rc90")):
    g = d.assign(gain=d[col] - d.macro_f1).groupby(["method", "fold"]).gain.mean().unstack(0)
    ps = {}
    for m in g.columns:
        if m == ref:
            continue
        dd = g[ref] - g[m]; ps[m] = (dd.mean(), int((dd > 0).sum()), wilcoxon(dd).pvalue)
    order = sorted(ps, key=lambda m: ps[m][2]); run = 0
    for i, m in enumerate(order):
        run = max(run, min(1, (len(order) - i) * ps[m][2]))
        out.append(dict(rule=rule, method=m, gain90_ref=g[ref].mean(), gain90_method=g[m].mean(), diff=ps[m][0],
                        wins=f"{ps[m][1]}/{len(g)}", p_raw=ps[m][2], p_holm=run))
G = pd.DataFrame(out); G.to_csv(os.path.join(R, "T1_gain90_tests.csv"), index=False)
print(G.round(4).to_string(index=False))
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "runs_repaired", "grud_*", "summary.json"))):
    s = json.load(open(f))
    if "grud_gx" not in s:
        continue
    gx, bx = np.array(s["grud_gx"]), np.array(s["grud_bx"])
    rows.append(dict(run=os.path.basename(os.path.dirname(f)), gx_mean=gx.mean(), gx_min=gx.min(), gx_max=gx.max(), bx_mean=bx.mean(),
                     decay_at_1s=np.exp(-np.maximum(0, gx * 1 + bx)).mean(), decay_at_10s=np.exp(-np.maximum(0, gx * 10 + bx)).mean(),
                     decay_at_60s=np.exp(-np.maximum(0, gx * 60 + bx)).mean()))
if not rows:
    raise SystemExit("No learned GRU-D input decay found. Unpack the v1.1 repaired baselines into runs_repaired/ first.")
D = pd.DataFrame(rows); D.to_csv(os.path.join(R, "grud_learned_decay.csv"), index=False)
print(D.describe().round(4).to_string())
