"""Step 8(c): cow-subsampling curve on the MmCows full kit; appends a section to kits/power.md."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
S = pd.read_csv(RELIA_ROOT + r"\kits\subsample_syn.csv")
rng = np.random.default_rng(0)


def unit(rd, pat):
    o = {}
    for f in glob.glob(os.path.join(rd, pat, "summary.json")):
        if "_smoke" in f:
            continue
        j = json.load(open(f)); o.setdefault(j["fold"], []).append(j["test_f1"])
    return {k: np.mean(v) for k, v in o.items()}


rows = []
for N in (4, 6, 8):
    if N == 8:  # the paper's runs already train on the 8 cows that are neither test nor validation cow (seeds 0, 1)
        T, E = unit(RELIA_ROOT + r"\IF_fusion\runs", "tmc_lf1.0_f*_s*"), unit(RELIA_ROOT + r"\IF_fusion\runs", "equal_lf1.0_f*_s*")
    else:
        T, E = unit(RELIA_ROOT + r"\IF_fusion\runs_sub", f"tmc_n{N}_lf1.0_f*_s0"), unit(RELIA_ROOT + r"\IF_fusion\runs_sub", f"equal_n{N}_lf1.0_f*_s0")
    k = sorted(set(T) & set(E))
    if not k:
        continue
    d = np.array([T[i] - E[i] for i in k])
    b = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    s = S[S.ntrain == N]
    rows.append(dict(N=N, folds=len(k), tmc=np.mean([T[i] for i in k]), equal=np.mean([E[i] for i in k]), gap=d.mean(),
                     lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), cowsA=int((d < 0).sum()),
                     p=wilcoxon(d).pvalue if len(d) > 5 else np.nan, syn=s.syn.mean(), syn_min=s.syn.min(), syn_max=s.syn.max(), draws=len(s)))
R = pd.DataFrame(rows)
L = ["\n## (c) Cow-subsampling curve, MmCows full kit (8 streams)\n",
     "Each fold trains on N of the 8 cows that are neither the test nor the validation cow (random draw per fold, same draw for GBM and "
     "networks). Syn: 5 draws for N = 4 and 6, 1 for N = 8 (paper's Syn uses all 9 non-test cows: +0.160). Networks: TMC rule and "
     "Equal-Att, 20 epochs, 1 seed for N = 4 and 6 (draw 0); N = 8 are the paper's runs (seeds 0 and 1).\n",
     "| Training cows N | Syn mean [min, max over draws] | TMC rule | Equal-Att | Gap TMC - Equal-Att [95% CI] | Cows where attention wins | Wilcoxon p | Sign rule (Syn > 0 -> attention) |",
     "|---|---|---|---|---|---|---|---|"]
for r in R.itertuples():
    L.append(f"| {r.N} | {r.syn:+.3f} [{r.syn_min:+.3f}, {r.syn_max:+.3f}] ({r.draws}) | {r.tmc:.3f} | {r.equal:.3f} | {r.gap:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | "
             f"{r.cowsA}/{r.folds} | {r.p:.3f} | {'right' if (r.syn > 0) == (r.gap < 0) else 'WRONG'} |")
txt = open(RELIA_ROOT + r"\kits\power.md", encoding="utf-8").read().split("\n## (c)")[0].rstrip() + "\n" + "\n".join(L) + "\n"
open(RELIA_ROOT + r"\kits\power.md", "w", encoding="utf-8").write(txt)
print("\n".join(L))
