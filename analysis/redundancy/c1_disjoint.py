"""Task C1: Syn and the Dempster-minus-attention gap on disjoint held-out animals.
Per kit: per-unit synergy d_c from the cached out-of-group HistGBM posteriors (exactly as syn_ci.py), per-unit gap from the stored
fusion runs, seed-averaged (UFRO: seeds 0-2 as in the paper; Arm20: seeds 0-2). 200 random splits of each kit's held-out units into halves
A and B (same split for every kit of a dataset): Syn_A = mean d_c over A, gap_B = mean gap over B. Writes redundancy/c1_disjoint_*.csv."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
os.environ.setdefault("DS", "mmcows")
from syn_ci import per_unit_syn, per_unit_f1

DIR_REDUND = RELIA_ROOT + r"\redundancy"; NS = 200
K = pd.read_csv(RELIA_ROOT + r"\kits\kits53_export.csv")


def a20_units(ds, kit):
    S = kit.split(","); D = RELIA_ROOT + r"\kits\arm20"
    T = pd.read_csv(os.path.join(D, "raw", f"{'Arm20c' if ds == 'arm20c' else 'Arm20e'}_Acc_GNSS_features.csv"))
    y, g = T.label.values, T.animal.values; CL = np.unique(y); A = np.unique(g)
    ld = lambda m: np.load(os.path.join(D, f"oof_{ds}_{'-'.join(m)}.npy"))
    Pj = ld(S); lp = sum(np.log(np.clip(ld([m]), 1e-6, 1)) for m in S)
    mf = lambda yy, pp: f1_score(yy, pp, average="macro", labels=np.unique(yy), zero_division=0)
    syn = {i: mf(y[g == a], CL[Pj[g == a].argmax(1)]) - mf(y[g == a], CL[lp[g == a].argmax(1)]) for i, a in enumerate(A)}
    rd = os.path.join(RELIA_ROOT + r"\IF_fusion", "runs_" + ds.replace("arm", "a"))
    f1 = lambda v: pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(rd, f"{v}_lf1.0_f*_s*", "summary.json"))]).groupby("fold").test_f1.mean()
    gap = (f1("tmc") - f1("equal")).dropna().to_dict()
    return syn, gap


def ufro_units(kit):
    # same seed pooling as kits/s5_results.py (copied, so that that script is not executed): seed 0 from IF_fusion, seeds 1-2 from the extra-seed runs
    def unit(v, kit):
        kt = "" if kit == "bacc,bgyr,bori,macc,mgyr,mmag" else "_K" + kit.replace(",", "-")
        o = {}
        for rd in (RELIA_ROOT + r"\IF_fusion\runs_uf", RELIA_ROOT + r"\IF_fusion\runs_uf"):
            for f in glob.glob(os.path.join(rd, f"{v}{kt}_lf1.0_f*_s*", "summary.json")):
                if "_smoke" in f:
                    continue
                j = json.load(open(f))
                if rd.startswith(RELIA_ROOT + r"\kits") and j["seed"] == 0:
                    continue
                o.setdefault(j["fold"], {})[j["seed"]] = j["test_f1"]
        return o
    T, E = unit("tmc", kit), unit("equal", kit)
    return {f: np.mean(list(T[f].values())) - np.mean(list(E[f].values())) for f in sorted(set(T) & set(E))}


rows = []
for _, r in K.iterrows():
    if r.ds.startswith("arm20"):
        syn, gap = a20_units(r.ds, r.kit)
    else:
        d = per_unit_syn(r.ds, r.kit); syn = dict(enumerate(d))
        if r.ds == "ufro":
            gap = ufro_units(r.kit)
        else:
            T, _ = per_unit_f1(r.ds, "tmc", r.kit); E, _ = per_unit_f1(r.ds, "equal", r.kit)
            gap = {f: T[f] - E[f] for f in sorted(set(T) & set(E))}
    for u in sorted(set(syn) & set(gap)):
        rows.append(dict(ds=r.ds, kit=r.kit, unit=u, d=syn[u], gap=gap[u]))
P = pd.DataFrame(rows); P.to_csv(os.path.join(DIR_REDUND, "c1_per_unit.csv"), index=False)
P["cattle"] = P.ds.isin(["mmcows", "ufro", "arm20c", "arm20e"])
# same-animal reference (all units)
same = P.groupby(["ds", "kit"]).agg(syn=("d", "mean"), gap=("gap", "mean"), cattle=("cattle", "first")).reset_index()
chk = same.merge(K[["ds", "kit", "syn", "gap"]], on=["ds", "kit"], suffixes=("", "_prev"))
print("max |syn - previous| =", (chk.syn - chk.syn_prev).abs().max(), "max |gap - previous| =", (chk.gap - chk.gap_prev).abs().max())


def summ(S):
    sr = (S.syn < 0) == (S.gap > 0)
    sf = np.where(S.syn < 0, np.maximum(S.gap, 0) * 0 + np.maximum(-S.gap, 0), np.maximum(S.gap, 0))
    return spearmanr(S.syn, S.gap)[0], int(sr.sum()), float(sf.mean())


rng = np.random.default_rng(0)
units = {ds: sorted(P[P.ds == ds].unit.unique()) for ds in P.ds.unique()}
split_rows = []
for s in range(NS):
    half = {ds: set(rng.permutation(u)[: len(u) // 2]) for ds, u in units.items()}
    A = P[[u in half[d] for d, u in zip(P.ds, P.unit)]]; B = P[[u not in half[d] for d, u in zip(P.ds, P.unit)]]
    for direction, (X1, X2) in (("A->B", (A, B)), ("B->A", (B, A))):
        S = X1.groupby(["ds", "kit"]).d.mean().rename("syn").to_frame().join(X2.groupby(["ds", "kit"]).gap.mean()).reset_index()
        S["cattle"] = S.ds.isin(["mmcows", "ufro", "arm20c", "arm20e"])
        for dn, Z in (("cattle", S[S.cattle]), ("human", S[~S.cattle]), ("all", S)):
            rho, ok, sf = summ(Z)
            # same-animal reference on the same half (Syn and gap both on X2)
            Z2 = X2.groupby(["ds", "kit"]).agg(syn=("d", "mean"), gap=("gap", "mean"), cattle=("cattle", "first")).reset_index()
            Z2 = Z2 if dn == "all" else Z2[Z2.cattle == (dn == "cattle")]
            rho2, ok2, sf2 = summ(Z2)
            split_rows.append(dict(split=s, dir=direction, domain=dn, kits=len(Z), sfD=float(np.maximum(-Z.gap, 0).mean()), sfA=float(np.maximum(Z.gap, 0).mean()), rho=rho, right=ok, shortfall=sf, rho_same_half=rho2, right_same_half=ok2, shortfall_same_half=sf2))
SR = pd.DataFrame(split_rows); SR.to_csv(os.path.join(DIR_REDUND, "c1_splits.csv"), index=False)
L = ["## C1: Syn and gap on disjoint held-out animals\n",
     "Per-unit synergy from the cached out-of-group HistGBM posteriors (identical to the paper's Syn) and per-unit Dempster-minus-attention gap "
     "(seed-averaged; UFRO 3 seeds as in the paper, Arm20 3 seeds). 200 random half-splits of each dataset's held-out units (same split for all kits of a dataset), "
     "both directions (Syn on A -> gap on B and B -> A), i.e. 400 evaluations. 'Same half' = Syn and gap both on the gap's half (half-size, same animals).\n",
     "Note: the GBM that produces each unit's out-of-group posterior was trained on the other units (including the other half); what C1 removes is the reuse of the "
     "same held-out animals for measuring Syn and for measuring the gap.\n",
     "| Domain | Kits | Same animals (all units): Spearman / sign right / shortfall | Disjoint halves: mean Spearman [2.5, 97.5%] | sign right mean [2.5, 97.5%] | shortfall mean | Same half (reference): mean Spearman / sign right / shortfall |",
     "|---|---|---|---|---|---|---|"]
for dn in ("cattle", "human", "all"):
    Z = same if dn == "all" else same[same.cattle == (dn == "cattle")]
    rho, ok, sf = summ(Z); X = SR[SR.domain == dn]
    L.append(f"| {dn} | {len(Z)} | {rho:.2f} / {ok} / {sf:.4f} | {X.rho.mean():.2f} [{X.rho.quantile(.025):.2f}, {X.rho.quantile(.975):.2f}] | "
             f"{X.right.mean():.1f} [{X.right.quantile(.025):.0f}, {X.right.quantile(.975):.0f}] | {X.shortfall.mean():.4f} (always D {X.sfD.mean():.4f}, always A {X.sfA.mean():.4f}) | "
             f"{X.rho_same_half.mean():.2f} / {X.right_same_half.mean():.1f} / {X.shortfall_same_half.mean():.4f} |")
L.append(f"\nShare of the 400 disjoint evaluations with Spearman < 0: cattle {(SR[SR.domain == 'cattle'].rho < 0).mean():.3f}, "
         f"human {(SR[SR.domain == 'human'].rho < 0).mean():.3f}, all {(SR[SR.domain == 'all'].rho < 0).mean():.3f}.\n")
open(os.path.join(DIR_REDUND, "c1_section.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))

