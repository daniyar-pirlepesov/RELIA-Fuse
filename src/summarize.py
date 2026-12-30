"""Aggregate scenario results: mean macro-F1 per method x scenario x severity, robustness, ECE,
and paired Wilcoxon tests over held-out groups (cows / subjects) of a reference method vs each other, Holm-corrected.

usage: python -W ignore summarize.py <ref>         (DS=pamap2 for the second dataset)
'all' = mean over the scenarios seen as augmentation types in training (MmCows M1-M5, PAMAP2 M2/M4/M5);
M6 (silent faults, never seen) is reported separately.
"""
import os, glob, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from paths import ROOT

P2 = os.environ.get("DS") == "pamap2"
R = os.path.join(ROOT, "results_p2" if P2 else "results")
files = glob.glob(os.path.join(R, "scen_*.csv")) + glob.glob(os.path.join(R, "m6_*.csv"))
df = pd.concat([pd.read_csv(f) for f in files])
df["method"] = df.method.str.replace("_lf1.0", "")
df = df.drop_duplicates(["method", "fold", "model_seed", "scenario", "severity", "seed"])
pd.set_option("display.width", 250)
clean = df[df.scenario == "clean"].groupby(["method", "fold"])[["macro_f1", "ece", "nll"]].mean().groupby("method").mean()
print("CLEAN\n", clean.sort_values("macro_f1", ascending=False).round(3).to_string())
sc = df[df.scenario != "clean"]
tab = sc.groupby(["scenario", "severity", "method"]).macro_f1.mean().unstack("method")
print("\nMACRO-F1 BY SCENARIO/SEVERITY\n", tab.round(3).to_string())
per = sc.groupby(["method", "fold", "scenario"]).macro_f1.mean().unstack("scenario")
seen = [c for c in per.columns if c != "M6"]
per["all"] = per[seen].mean(1)
auc = per.groupby("method").mean()
print("\nROBUSTNESS (mean F1 over severities 0.1-0.9)\n", auc.sort_values("all", ascending=False).round(3).to_string())
print("\nECE under missingness (seen types)\n", sc[sc.scenario != "M6"].groupby("method").ece.mean().sort_values().round(3).to_string())
ref = sys.argv[1] if len(sys.argv) > 1 else "relia2"


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1, run)
    return adj


for col in ["all"] + (["M6"] if "M6" in per.columns else []):
    print(f"\nWILCOXON ({col}) {ref} vs others, per held-out group, Holm-adjusted")
    out = []
    for m in auc.index:
        if m == ref or pd.isna(auc.loc[m, col]):
            continue
        d = (per.loc[ref, col] - per.loc[m, col]).dropna().values
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        out.append((m, d.mean(), int((d > 0).sum()), len(d), p))
    adj = holm(np.array([o[4] for o in out]))
    for (m, dm, w, n, p), pa in sorted(zip(out, adj), key=lambda t: -t[0][1]):
        print(f"  {m:12s} diff {dm:+.3f}  wins {w}/{n}  p={p:.4f}  p_holm={pa:.4f}")
auc.to_csv(os.path.join(R, "robustness_auc.csv")); tab.to_csv(os.path.join(R, "f1_by_severity.csv"))
per.to_csv(os.path.join(R, "robustness_per_group.csv"))
