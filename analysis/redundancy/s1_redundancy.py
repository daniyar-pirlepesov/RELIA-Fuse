"""task: redundancy-aware evidential rules from saved TMC-rule modality opinions (inference only).
Opinions: kits/opinions(+_val) for the 51 paper kits, redundancy/opinions(+_val) for the 2 Arm20 kits (re-inferred by s0_infer_a20.py).
Rules (per window, from the per-modality Dirichlet alphas; p_m = alpha_m / S_m, u_m = K / S_m):
  DS      paper's TMC rule (reduced Dempster)
  PROD    product of p_m;   LAVG  mean of p_m (context only)
  AVG-SL  Josang averaging (cumulative-for-dependent) fusion, M sources: b = sum_i b_i/u_i / sum_i 1/u_i, u = M / sum_i 1/u_i; P = b + u/K
  TEMP    Q ~ q * prod_m (p_m / q)^w            (w = 1 -> PROD/q; w = 1/M -> geometric-mean pool)
  TEMP-u  Q ~ q * prod_m (p_m / q)^(w (1 - u_m))
          q = the heads' own mean opinion on the fold's validation animal (label-free). w in {0.25, 0.5, 0.75, 1.0} chosen on the
          validation animal of each fold/seed (macro-F1, ties -> larger w); ORACLE-w = best fixed w per kit on test (max over TEMP, TEMP-u).
NOTE: the literal tempered product log Q = w * sum_m log p_m has the same argmax for every w > 0 (identical to PROD), so the
      tempering is defined relative to the prior q, which is where over-counting of shared evidence shows up.
"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
sys.path.insert(0, RELIA_ROOT + r"\kits")
from s1_analyze import ds_combine, norm_log, unit_f1, macro_f1, FULL

DIR_REDUND = RELIA_ROOT + r"\redundancy"; WS = [0.25, 0.5, 0.75, 1.0]
KITS = pd.read_csv(RELIA_ROOT + r"\kits\kits53_export.csv")


def eq_units(ds, kit):
    if ds.startswith("arm20"):
        out = {}
        for f in glob.glob(os.path.join(RELIA_ROOT + r"\IF_fusion", "runs_" + ds.replace("arm", "a"), "equal_lf1.0_f*_s*", "summary.json")):
            j = json.load(open(f)); out.setdefault(j["fold"], []).append(j["test_f1"])
        return {k: float(np.mean(v)) for k, v in out.items()}
    return unit_f1(ds, "equal", kit)


def rules(A, q, ws):
    K = A.shape[-1]; S = A.sum(-1); P = A / S[..., None]; u = K / S; b = (A - 1) / S[..., None]
    lp, lq = np.log(np.clip(P, 1e-12, 1)), np.log(np.clip(q, 1e-12, 1))
    iu = 1 / u
    bA = (b * iu[..., None]).sum(1) / iu.sum(1, keepdims=True); uA = A.shape[1] / iu.sum(1)
    out = {"DS": ds_combine(A).argmax(1), "PROD": lp.sum(1).argmax(1), "LAVG": P.mean(1).argmax(1),
           "AVGSL": (bA + uA[:, None] / K).argmax(1)}
    for w in ws:
        out[f"TEMP_{w}"] = (lq + (w * (lp - lq)).sum(1)).argmax(1)
        out[f"TEMPU_{w}"] = (lq + (w * (1 - u)[..., None] * (lp - lq)).sum(1)).argmax(1)
    return out


rows = []
for _, k in KITS.iterrows():
    kitn = "-".join(FULL[k.ds].split(",")) if (k.ds in FULL and k.kit == FULL[k.ds]) else k.kit.replace(",", "-")
    base = RELIA_ROOT + r"\redundancy" if k.ds.startswith("arm20") else RELIA_ROOT + r"\kits"
    for fp in sorted(glob.glob(os.path.join(base, "opinions", f"{k.ds}__{kitn}__tmc__f*_s*.npz"))):
        z = np.load(fp); zv = np.load(fp.replace("opinions", "opinions_val"))
        A, Av = z["alpha_m"].astype(np.float64), zv["alpha_m"].astype(np.float64)
        q = (Av / Av.sum(-1, keepdims=True)).mean((0, 1))
        rt, rv = rules(A, q, WS), rules(Av, q, WS)
        r = dict(ds=k.ds, kit=k.kit, fold=int(z["fold"]), seed=int(z["seed"]), M=A.shape[1])
        for n, a in rt.items():
            r[n] = macro_f1(z["y"], a)
        for fam in ("TEMP", "TEMPU"):
            vf = [macro_f1(zv["y"], rv[f"{fam}_{w}"]) for w in WS]
            wbest = WS[max(range(len(WS)), key=lambda i: (round(vf[i], 10), WS[i]))]
            r[fam] = r[f"{fam}_{wbest}"]; r[f"w_{fam}"] = wbest
        rows.append(r)
U = pd.DataFrame(rows); U.to_csv(os.path.join(DIR_REDUND, "redundancy_rules_per_unit.csv"), index=False)
G = U.groupby(["ds", "kit", "fold"]).mean(numeric_only=True).reset_index()
RN = ["DS", "PROD", "LAVG", "AVGSL", "TEMP", "TEMPU"] + [f"TEMP_{w}" for w in WS] + [f"TEMPU_{w}" for w in WS]
out = []
for (ds, kit), g in G.groupby(["ds", "kit"], sort=False):
    E = eq_units(ds, kit); g = g[g.fold.isin(E)]; e = np.array([E[f] for f in g.fold])
    rec = dict(ds=ds, kit=kit, cattle=ds in ("mmcows", "ufro", "arm20c", "arm20e"), M=int(g.M.iloc[0]), units=len(g), equal=e.mean(),
               w_TEMP=g.w_TEMP.mean(), w_TEMPU=g.w_TEMPU.mean())
    for n in RN:
        rec[n] = g[n].mean()
    rec["ORACLE"] = max(rec[f"{f}_{w}"] for f in ("TEMP", "TEMPU") for w in WS)
    rec["w_oracle"] = max(((rec[f"{f}_{w}"], w) for f in ("TEMP", "TEMPU") for w in WS))[1]
    out.append(rec)
R = pd.DataFrame(out).merge(KITS[["ds", "kit", "syn", "ind"]], on=["ds", "kit"])
R["best_ev"] = R[["DS", "AVGSL", "TEMP", "TEMPU"]].max(1)
R.to_csv(os.path.join(DIR_REDUND, "redundancy_rules_kits.csv"), index=False)

wp = lambda d: (wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else 1.0)
NM = {"PROD": "PROD (product)", "LAVG": "LAvg (context)", "AVGSL": "AVG-SL (Josang averaging)", "TEMP": "TEMP (w on val)", "TEMPU": "TEMP-u (w on val)",
      "ORACLE": "ORACLE-w (test, upper bound)", "best_ev": "best of DS/AVG-SL/TEMP/TEMP-u (test-picked)"}
L = ["# redundancy-aware evidential rules (inference only)\n",
     f"Saved TMC-rule modality opinions, {len(U)} fold x seed units, seed-averaged per held-out animal; Equal-Att per-animal F1 from the stored runs "
     "(UFRO and MmCows: the paper's seeds, i.e. the same seeds as the opinions). Arm20 opinions were re-inferred from the saved checkpoints "
     "(fused posterior reproduced exactly).\n",
     "Rules: AVG-SL = Josang averaging fusion for dependent sources (M-source form: b = sum b_i/u_i / sum 1/u_i, u = M / sum 1/u_i). "
     "TEMP: Q ~ q * prod_m (p_m/q)^w; TEMP-u: exponent w(1-u_m); q = the heads' mean opinion on the fold's validation animal (no labels). "
     "w in {0.25, 0.5, 0.75, 1} chosen per fold on the validation animal. w = 1 is the full product with label-free prior correction; "
     "w = 1/M is the geometric-mean (log-linear) pool. Note: the literal tempered product w*sum log p_m has the same argmax for every w (it equals PROD), "
     "so tempering only matters relative to a prior.\n",
     "## Per domain\n",
     "| Domain | Rule | Mean F1 | Change vs DS | Wilcoxon p (kits) | Kits better / worse | Mean shortfall vs max(DS, Att) | Att>DS kits now >= Att | Spearman(Syn, rule - Att) |",
     "|---|---|---|---|---|---|---|---|---|"]
for dn, S in (("cattle (%d)" % R.cattle.sum(), R[R.cattle]), ("human (%d)" % (~R.cattle).sum(), R[~R.cattle]), ("all (%d)" % len(R), R)):
    att_wins = S[S.equal > S.DS]; mx = np.maximum(S.DS, S.equal)
    L.append(f"| {dn} | DS (paper) | {S.DS.mean():.4f} | 0 | -- | -- | {(mx - S.DS).mean():.4f} | 0/{len(att_wins)} | {spearmanr(S.syn, S.DS - S.equal)[0]:.2f} |")
    L.append(f"| {dn} | Equal-Att | {S.equal.mean():.4f} | {(S.equal - S.DS).mean():+.4f} | {wp(S.equal - S.DS):.3f} | {int((S.equal > S.DS).sum())} / {int((S.equal < S.DS).sum())} | {(mx - S.equal).mean():.4f} | -- | -- |")
    for n in ("PROD", "LAVG", "AVGSL", "TEMP", "TEMPU", "ORACLE", "best_ev"):
        d = S[n] - S.DS
        L.append(f"| {dn} | {NM[n]} | {S[n].mean():.4f} | {d.mean():+.4f} | {wp(d.values):.3g} | {int((d > 1e-9).sum())} / {int((d < -1e-9).sum())} | "
                 f"{(mx - S[n]).mean():.4f} | {int((att_wins[n] >= att_wins.equal).sum())}/{len(att_wins)} | {spearmanr(S.syn, S[n] - S.equal)[0]:.2f} |")
L += ["", "Att>DS kits now >= Att: of the kits where Equal-Att beat DS, how many the rule matches or beats Equal-Att. "
      "Shortfall = max(DS, Equal-Att) - rule (negative = rule better than both).\n",
      "## Chosen w (validation animal, per fold/seed; kit mean)\n",
      "| Domain | Rule | share w=0.25 / 0.5 / 0.75 / 1.0 (units) | kit-mean w: median [min, max] | Spearman(w, Syn) p | Spearman(w, Ind) p |", "|---|---|---|---|---|---|"]
for dn, S, Uu in (("cattle", R[R.cattle], U[U.ds.isin(["mmcows", "ufro", "arm20c", "arm20e"])]), ("human", R[~R.cattle], U[~U.ds.isin(["mmcows", "ufro", "arm20c", "arm20e"])]), ("all", R, U)):
    for fam in ("TEMP", "TEMPU"):
        sh = " / ".join(f"{(Uu['w_' + fam] == w).mean():.2f}" for w in WS)
        a, b = spearmanr(S["w_" + fam], S.syn), spearmanr(S["w_" + fam], S.ind)
        L.append(f"| {dn} | {fam} | {sh} | {S['w_' + fam].median():.2f} [{S['w_' + fam].min():.2f}, {S['w_' + fam].max():.2f}] | "
                 f"{a[0]:+.2f} ({a[1]:.3f}) | {b[0]:+.2f} ({b[1]:.3f}) |")
L += ["", "## Cattle kits\n", "| Kit | M | Syn | DS | Equal-Att | PROD | AVG-SL | TEMP (w) | TEMP-u (w) | ORACLE-w (w) |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in R[R.cattle].itertuples():
    L.append(f"| {r.ds} {r.kit} | {r.M} | {r.syn:+.3f} | {r.DS:.3f} | {r.equal:.3f} | {r.PROD:.3f} | {r.AVGSL:.3f} | {r.TEMP:.3f} ({r.w_TEMP:.2f}) | "
             f"{r.TEMPU:.3f} ({r.w_TEMPU:.2f}) | {r.ORACLE:.3f} ({r.w_oracle}) |")
open(os.path.join(DIR_REDUND, "redundancy_rules.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
