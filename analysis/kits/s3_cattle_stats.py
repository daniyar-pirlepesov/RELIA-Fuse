"""Step 3: statistics for the cattle sign-rule result (13/15) and the cattle Spearman (-0.68). CPU only, no training.
usage: py s3_cattle_stats.py [gaps.csv]   (default: results_red/syn_ci.csv; a re-estimate with more seeds can be passed)"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest, spearmanr
from itertools import combinations

src = sys.argv[1] if len(sys.argv) > 1 else RELIA_ROOT + r"\IF_fusion\results_red\syn_ci.csv"
outmd = sys.argv[2] if len(sys.argv) > 2 else RELIA_ROOT + r"\kits\cattle_stats.md"
R = pd.read_csv(src); C = R[R.ds.isin(["mmcows", "ufro"])].reset_index(drop=True)
if len(sys.argv) > 3:  # extra cattle kits (e.g. Arm20), rows in syn_ci.csv format; its two tables are one farm
    X = pd.read_csv(sys.argv[3]); X["ds"] = "arm20"
    C = pd.concat([C, X[C.columns.intersection(X.columns)]], ignore_index=True)
FARM_MAJ = C.groupby("ds").gap.apply(lambda s: (s > 0).mean() > 0.5)  # in-farm majority operator (uses the outcomes: oracle)
n = len(C)
Dwin = C.gap > 0
rules = {"synergy sign rule (Dempster iff Syn<0)": C.syn < 0,
         "always Dempster": pd.Series(True, index=C.index),
         "always attention": pd.Series(False, index=C.index),
         "farm identity (in-farm majority, uses outcomes)": C.ds.map(FARM_MAJ).astype(bool)}
best = np.maximum(C.tmc, C.equal)
L = []
L.append(f"# Cattle sign-rule statistics (step 3)\n\nSource of gaps: `{src}` ({n} cattle kits: "
         f"{int((C.ds == 'mmcows').sum())} MmCows, {int((C.ds == 'ufro').sum())} UFRO-Collar, {int((C.ds == 'arm20').sum())} Arm20). Farm identity = "
         + "; ".join(f"{k}: {'Dempster' if v else 'attention'}" for k, v in FARM_MAJ.items()) + " (in-farm majority; uses outcomes).\n")
L.append("| Rule | Right (of %d) | Exact binomial p vs 0.5 (two-sided) | one-sided | Mean shortfall |" % n)
L.append("|---|---|---|---|---|")
ok = {}
for k, ch in rules.items():
    ok[k] = (ch == Dwin).values
    r = int(ok[k].sum())
    sf = float((best - np.where(ch, C.tmc, C.equal)).mean())
    L.append(f"| {k} | {r} | {binomtest(r, n, 0.5).pvalue:.4f} | {binomtest(r, n, 0.5, alternative='greater').pvalue:.4f} | {sf:.4f} |")
L.append("")
L.append("Paired comparison of the synergy rule with each alternative (exact McNemar = binomial test on discordant kits):\n")
L.append("| Alternative | Kits only synergy right | Kits only alternative right | exact p (two-sided) |")
L.append("|---|---|---|---|")
s = ok["synergy sign rule (Dempster iff Syn<0)"]
for k in list(rules)[1:]:
    a, b = int((s & ~ok[k]).sum()), int((~s & ok[k]).sum())
    p = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
    L.append(f"| {k} | {a} | {b} | {p:.4f} |")
L.append("")
rho, p = spearmanr(C.syn, C.gap)
rng = np.random.default_rng(0); B = 200000
farms = C.ds.values; g = C.gap.values.copy(); x = C.syn.values
from scipy.stats import rankdata
rx = rankdata(x)
def sp(gv):
    return np.corrcoef(rx, rankdata(gv))[0, 1]
null = np.empty(B)
idx = {f: np.where(farms == f)[0] for f in np.unique(farms)}
for b in range(B):
    gp = g.copy()
    for f, ii in idx.items():
        gp[ii] = g[rng.permutation(ii)]
    null[b] = sp(gp)
p_within = (np.sum(null <= rho) + 1) / (B + 1)
# exact enumeration is infeasible (6! * 9! = 261M); 200k Monte-Carlo permutations
L.append(f"## Spearman correlation of Syn and the gap, cattle kits\n")
L.append(f"* Pooled Spearman = {rho:.3f}, asymptotic p = {p:.4f} (two-sided).")
L.append(f"* Permutation test that permutes gaps **within farm** ({B:,} permutations; keeps each farm's gap distribution, so a farm-level "
         f"offset alone cannot create the correlation): one-sided p = {p_within:.4f}; null mean {null.mean():.3f}, null 2.5-97.5% "
         f"[{np.percentile(null, 2.5):.3f}, {np.percentile(null, 97.5):.3f}].")
nullf = np.array([sp(g[rng.permutation(n)]) for _ in range(50000)])
L.append(f"* For comparison, an unrestricted permutation (all {n} kits): one-sided p = {(np.sum(nullf <= rho) + 1) / 50001:.4f}.")
for f in np.unique(farms):
    ii = idx[f]
    r_, p_ = spearmanr(x[ii], g[ii])
    L.append(f"* Within {f} ({len(ii)} kits): Spearman = {r_:.3f}, p = {p_:.3f}.")
# stratified (within-farm, weighted by n-1) estimate
w = {f: len(ii) - 1 for f, ii in idx.items()}
strat = sum(w[f] * spearmanr(x[idx[f]], g[idx[f]])[0] for f in idx) / sum(w.values())
L.append(f"* Farm-stratified Spearman (within-farm correlations, weighted by n-1) = {strat:.3f}.")
L.append("")
L.append("## Per-kit outcomes\n")
L.append("| Farm | Kit | Round | Syn | Gap (D-A) | Seeds | Synergy right | Farm rule right |")
L.append("|---|---|---|---|---|---|---|---|")
for i, r in C.iterrows():
    L.append(f"| {r.ds} | {r.kit} | {int(r['round'])} | {r.syn:+.3f} | {r.gap:+.3f} | {int(r.seeds)} | {'yes' if s[i] else 'NO'} | "
             f"{'yes' if ok['farm identity (in-farm majority, uses outcomes)'][i] else 'NO'} |")
open(outmd, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))



