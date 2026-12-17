"""Step 7: does the rule choice transfer across farms? Leave-one-farm-out over the cattle kits.
For each held-out farm, rules are fitted on the other farm(s) only and applied to the held-out farm's kits.
  sign rule (zero threshold)     : Dempster iff Syn < 0 (nothing fitted)
  fitted threshold               : Dempster iff s*(Syn - t) < 0, t and s chosen on the training farms (min. shortfall)
  majority operator              : the operator that won more kits on the training farms (the out-of-farm version of
                                   'farm identity': a farm's identity rule cannot be applied to a farm it has never seen)
  always Dempster / always attention
  oracle farm identity           : the in-farm majority of the HELD-OUT farm (uses test outcomes; upper reference only)
usage: py s7_crossfarm.py [gaps.csv] [extra_kits.csv]  (extra_kits.csv: rows ds,kit,syn,tmc,equal for a third farm)"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import sys
import numpy as np, pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else RELIA_ROOT + r"\IF_fusion\results_red\syn_ci.csv"
R = pd.read_csv(src); R = R[R.ds.isin(["mmcows", "ufro"])][["ds", "kit", "syn", "tmc", "equal"]]
if len(sys.argv) > 2:
    X = pd.read_csv(sys.argv[2])[["ds", "kit", "syn", "tmc", "equal"]]; X["ds"] = "arm20"  # both Arm20 tables come from one farm
    R = pd.concat([R, X], ignore_index=True)
R = R.reset_index(drop=True); R["gap"] = R.tmc - R.equal


def sf(S, chooseD):
    return np.maximum(S.tmc, S.equal) - np.where(chooseD, S.tmc, S.equal)


def fit_thr(S):
    xs = np.sort(S.syn.unique()); c = np.concatenate([[xs[0] - 1], (xs[1:] + xs[:-1]) / 2, [xs[-1] + 1]])
    best = None
    for s in (1, -1):
        for t in c:
            v = sf(S, s * (S.syn - t) < 0).mean()
            if best is None or v < best[0] - 1e-12:
                best = (v, s, t)
    return best[1], best[2]


rows = []
for farm in R.ds.unique():
    tr, te = R[R.ds != farm], R[R.ds == farm]
    s, t = fit_thr(tr)
    maj = (tr.gap > 0).mean() >= 0.5
    own = (te.gap > 0).mean() >= 0.5
    rules = {"sign rule (zero threshold)": te.syn < 0, f"fitted threshold": s * (te.syn - t) < 0,
             "majority operator of other farm(s)": np.full(len(te), maj), "always Dempster": np.ones(len(te), bool),
             "always attention": np.zeros(len(te), bool), "oracle farm identity (uses test outcomes)": np.full(len(te), own)}
    for k, ch in rules.items():
        rows.append(dict(held_out=farm, rule=k, kits=len(te), right=int((np.asarray(ch) == (te.gap > 0).values).sum()),
                         shortfall=float(sf(te, np.asarray(ch)).mean()),
                         note=(f"t={t:+.3f}, Dempster iff {'Syn<t' if s > 0 else 'Syn>t'}" if k == "fitted threshold" else
                               ("Dempster" if maj else "attention") if k.startswith("majority") else "")))
T = pd.DataFrame(rows)
P = T.groupby("rule", sort=False).apply(lambda d: pd.Series(dict(kits=d.kits.sum(), right=d.right.sum(),
                                                                  shortfall=(d.shortfall * d.kits).sum() / d.kits.sum()))).reset_index()
pd.set_option("display.width", 200)
print(T.round(4).to_string()); print(); print(P.round(4).to_string())
L = ["# Cross-farm transfer of the rule choice (step 7)\n", f"Kits: {len(R)} cattle kits from farms {', '.join(R.ds.unique())}. "
     "Rules are fitted on the other farm(s) only.\n", "## Per held-out farm\n", "| Held-out farm | Rule | Kits | Right | Mean shortfall | Fitted |",
     "|---|---|---|---|---|---|"]
L += [f"| {r.held_out} | {r.rule} | {r.kits} | {r.right} | {r.shortfall:.4f} | {r.note} |" for r in T.itertuples()]
L += ["", "## Pooled over held-out farms\n", "| Rule | Kits | Right | Mean shortfall |", "|---|---|---|---|"]
L += [f"| {r.rule} | {int(r.kits)} | {int(r.right)} | {r.shortfall:.4f} |" for r in P.itertuples()]
open(RELIA_ROOT + r"\kits\crossfarm.md", "w", encoding="utf-8").write("\n".join(L) + "\n")

