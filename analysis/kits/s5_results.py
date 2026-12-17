"""Step 5: UFRO-Collar gaps averaged over seeds 0 (original runs_uf) + 1, 2 (IF_fusion/runs_uf).
Writes kits/syn_ci_reest.csv = results_red/syn_ci.csv with the UFRO rows re-estimated (same bootstrap as syn_ci.py) and
kits/seeds_ufro.md."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOTS = [RELIA_ROOT + r"\IF_fusion\runs_uf", RELIA_ROOT + r"\IF_fusion\runs_uf"]
FULL = "bacc,bgyr,bori,macc,mgyr,mmag"
rng = np.random.default_rng(0); B = 5000


def unit(v, kit):
    kt = "" if kit == FULL else "_K" + kit.replace(",", "-")
    o = {}
    for rd in ROOTS:
        for f in glob.glob(os.path.join(rd, f"{v}{kt}_lf1.0_f*_s*", "summary.json")):
            if "_smoke" in f:
                continue
            j = json.load(open(f))
            if rd.startswith(RELIA_ROOT + r"\kits") and j["seed"] == 0:
                continue  # the reproducibility check of seed 0 is not a new seed
            o.setdefault(j["fold"], {})[j["seed"]] = j["test_f1"]
    return o


def boot(x):
    idx = rng.integers(0, len(x), (B, len(x))); m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


R = pd.read_csv(RELIA_ROOT + r"\IF_fusion\results_red\syn_ci.csv")
rows = []
L = ["# UFRO-Collar with three seeds (step 5)\n", "| Kit | Seeds (complete folds) | Gap s0 (paper) | Gap s0-2 | 95% CI | Per-seed gaps | Syn | Sign rule s0 / s0-2 |", "|---|---|---|---|---|---|---|---|"]
for i, r in R[R.ds == "ufro"].iterrows():
    T, E = unit("tmc", r.kit), unit("equal", r.kit)
    seeds = sorted({s for d in T.values() for s in d} & {s for d in E.values() for s in d})
    seeds = [s for s in seeds if all(s in T.get(f, {}) and s in E.get(f, {}) for f in range(10))]
    gap_unit = np.array([np.mean([T[f][s] for s in seeds]) - np.mean([E[f][s] for s in seeds]) for f in range(10)])
    per_seed = [np.mean([T[f][s] - E[f][s] for f in range(10)]) for s in seeds]
    lo, hi = boot(gap_unit)
    R.loc[i, ["gap", "gap_lo", "gap_hi", "seeds"]] = [gap_unit.mean(), lo, hi, len(seeds)]
    R.loc[i, "tmc"] = np.mean([np.mean([T[f][s] for s in seeds]) for f in range(10)])
    R.loc[i, "equal"] = np.mean([np.mean([E[f][s] for s in seeds]) for f in range(10)])
    R.loc[i, "better"] = "Dempster" if gap_unit.mean() > 0 else "attention"
    R.loc[i, "gap_sig"] = (lo > 0) or (hi < 0)
    old = pd.read_csv(RELIA_ROOT + r"\IF_fusion\results_red\syn_ci.csv").loc[i]
    ok0, ok = (r.syn < 0) == (old.gap > 0), (r.syn < 0) == (gap_unit.mean() > 0)
    L.append(f"| {r.kit} | {len(seeds)} | {old.gap:+.3f} | {gap_unit.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
             f"{', '.join(f'{x:+.3f}' for x in per_seed)} | {r.syn:+.3f} | {'yes' if ok0 else 'NO'} / {'yes' if ok else 'NO'} |")
R.to_csv(RELIA_ROOT + r"\kits\syn_ci_reest.csv", index=False)
U = R[R.ds == "ufro"]; C = R[R.ds.isin(["mmcows", "ufro"])]
L += ["", f"* UFRO sign rule right: {int(((U.syn < 0) == (U.gap > 0)).sum())}/9; Spearman within UFRO {spearmanr(U.syn, U.gap)[0]:.2f} "
      f"(p={spearmanr(U.syn, U.gap)[1]:.3f}); gap CI excludes zero in {int(U.gap_sig.sum())}/9.",
      f"* All 15 cattle kits: sign rule right {int(((C.syn < 0) == (C.gap > 0)).sum())}/15; Spearman {spearmanr(C.syn, C.gap)[0]:.2f} (p={spearmanr(C.syn, C.gap)[1]:.4f}).",
      f"* All 51 kits: sign rule right {int(((R.syn < 0) == (R.gap > 0)).sum())}/51; Spearman {spearmanr(R.syn, R.gap)[0]:.2f}."]
best = np.maximum(C.tmc, C.equal)
L.append(f"* Cattle shortfall: synergy rule {(best - np.where(C.syn < 0, C.tmc, C.equal)).mean():.4f}, always Dempster {(best - C.tmc).mean():.4f}, "
         f"always attention {(best - C.equal).mean():.4f}.")
open(RELIA_ROOT + r"\kits\seeds_ufro.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

