"""v6 summary: new baselines on MmCows and UFRO full kits; pre-registered UFRO kit test (PREREGISTRATION_5)."""
import os, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from data import ROOT

OD = os.path.join(ROOT, "results_red")


def f1s(rd, v, kt=""):
    d = {}
    for f in glob.glob(os.path.join(ROOT, rd, f"{v}{kt}_lf1.0_f*_s*", "summary.json")):
        j = json.load(open(f)); d.setdefault(j["fold"], []).append(j["test_f1"])
    return pd.Series({k: np.mean(x) for k, x in d.items()}).sort_index()


for rd, name in (("runs", "MmCows"), ("runs_uf", "UFRO")):
    print("==", name, "full kit")
    S = {v: f1s(rd, v) for v in ("relia3", "relia2", "tmc", "equal", "concat", "late", "lavg", "tokfuse", "moe")}
    S = {v: s for v, s in S.items() if len(s) == 10}
    for v, s in S.items():
        print(f"  {v:8s} {s.mean():.3f} +- {s.std():.3f}")
    ref = "relia3"
    for v in ("tokfuse", "moe"):
        if v in S and ref in S:
            d = S[ref] - S[v]
            print(f"  {ref}-{v}: {d.mean():+.3f}, {int((d > 0).sum())}/10 cows, Wilcoxon p={wilcoxon(d).pvalue:.3f}")

# PREREGISTRATION_5 test
syn = pd.read_csv(os.path.join(OD, "synergy.csv")); syn = syn[syn.ds == "ufro"].drop_duplicates("kit", keep="last")
FULL = "bacc,bgyr,bori,macc,mgyr,mmag"
rows = []
for _, r in syn.iterrows():
    kt = "" if r.kit == FULL else "_K" + r.kit.replace(",", "-")
    T, E, L = f1s("runs_uf", "tmc", kt), f1s("runs_uf", "equal", kt), f1s("runs_uf", "lavg", kt)
    rows.append(dict(ds="ufro", kit=r.kit, new=1, syn=r.synergy, ind=r.F_product - r.F_mean, tmc=T.mean(), equal=E.mean(), lavg=L.mean(),
                     delta=(T - E).mean(), cowsD=int(((T - E) > 0).sum()), n=len(T), round=5))
R = pd.DataFrame(rows)
R["pred"] = np.where(R.syn < 0, "Dempster", "attention"); R["won"] = np.where(R.delta > 0, "Dempster", "attention")
R["ok"] = R.pred == R.won
print(R.round(3).to_string())
print("sign rule correct", int(R.ok.sum()), "/", len(R), "| Spearman", spearmanr(R.syn, R.delta))
pi = R[R.ind > 0.01]
print("product>average where Ind>0.01:", int((pi.tmc > pi.lavg).sum()), "/", len(pi), "| all kits", int((R.tmc > R.lavg).sum()), "/", len(R))
best = R[["tmc", "equal"]].max(axis=1)
print("shortfall: Dempster", round((best - R.tmc).mean(), 4), "attention", round((best - R.equal).mean(), 4),
      "synergy rule", round((best - np.where(R.syn < 0, R.tmc, R.equal)).mean(), 4))
R[["ds", "kit", "new", "syn", "tmc", "equal", "delta", "round"]].to_csv(os.path.join(OD, "rule_test_ufro.csv"), index=False)
R.to_csv(os.path.join(OD, "rule_test_ufro_full.csv"), index=False)
