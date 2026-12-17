"""matched prior correction (pi^(M/2-1)) and how close the TMC rule is to the product (inference only).
Reuses the step-1 opinions (kits/opinions, re-inferred from the saved TMC-rule checkpoints) and functions from kits/s1_analyze.py.
Writes prior/prior_matched_and_tmc.md, prior/prior_matched_kits.csv, prior/tmc_vs_product_kits.csv. Does not touch files in kits/.
"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
sys.path.insert(0, RELIA_ROOT + r"\kits")
from s1_analyze import ROOT, DIR_KITS, FULL, yc, ds_combine, norm_log, unit_f1, macro_f1

DIR_PRIOR = RELIA_ROOT + r"\prior"
K51 = pd.read_csv(os.path.join(ROOT, "results_red", "syn_ci.csv"))
rows, brow, U_all = [], [], {"cattle": [], "human": []}
for _, r in K51.iterrows():
    kitn = "-".join(FULL[r.ds].split(",")) if r.kit == FULL[r.ds] else r.kit.replace(",", "-")
    files = sorted(glob.glob(os.path.join(DIR_KITS, "opinions", f"{r.ds}__{kitn}__tmc__f*_s*.npz")))
    y_all, cow = yc(r.ds); NG = int(cow.max()) + 1
    dom = "cattle" if r.ds in ("mmcows", "ufro") else "human"
    for fpath in files:
        z = np.load(fpath)
        A, y, f, s = z["alpha_m"].astype(np.float64), z["y"], int(z["fold"]), int(z["seed"])
        M, K = A.shape[1], A.shape[2]
        tr = (cow != f) & (cow != (f + 1) % NG)
        pi = np.bincount(y_all[tr], minlength=K) + 1.0; pi /= pi.sum()
        E = A / A.sum(-1, keepdims=True)
        pDS = ds_combine(A); lprod = np.log(E).sum(1); e = M / 2 - 1
        P = {"DS": pDS, "PROD": norm_log(lprod),
             "DS_pim": norm_log(np.log(np.clip(pDS, 1e-12, 1)) - e * np.log(pi)), "PROD_pim": norm_log(lprod - e * np.log(pi))}
        row = dict(ds=r.ds, kit=r.kit, fold=f, seed=s, M=M, chk=float(np.abs(pDS - z["p_saved"]).max()))
        for k, p in P.items():
            row[k] = macro_f1(y, p.argmax(1))
        rows.append(row)
        # task B
        u = K / A.sum(-1)                        # (N, M) uncertainty mass per modality
        U_all[dom].append(u.ravel())
        aDS = pDS.argmax(1)
        brow.append(dict(ds=r.ds, kit=r.kit, dom=dom, fold=f, seed=s, n=len(y), M=M, u_med=np.median(u),
                         agree_prod=(aDS == lprod.argmax(1)).mean(), agree_lavg=(aDS == E.mean(1).argmax(1)).mean(),
                         prod_lavg=(lprod.argmax(1) == E.mean(1).argmax(1)).mean()))
U = pd.DataFrame(rows)
print("max |p_DS - p_saved| =", U.chk.max(), "units", len(U))
G = U.groupby(["ds", "kit", "fold"]).mean(numeric_only=True).reset_index()
out = []
for (ds, kit), g in G.groupby(["ds", "kit"], sort=False):
    Eq = unit_f1(ds, "equal", kit); g = g[g.fold.isin(Eq)]; e = np.array([Eq[k] for k in g.fold])
    rec = dict(ds=ds, kit=kit, cattle=ds in ("mmcows", "ufro"), M=int(g.M.iloc[0]), DS=g.DS.mean(), equal=e.mean(), gap_DS=(g.DS.values - e).mean())
    for k in ("PROD", "DS_pim", "PROD_pim"):
        rec[k] = g[k].mean(); rec["d_" + k] = (g[k] - g.DS).mean(); rec["gap_" + k] = (g[k].values - e).mean()
    out.append(rec)
R = pd.DataFrame(out).merge(K51[["ds", "kit", "syn"]], on=["ds", "kit"])
for t in ("DS", "PROD", "DS_pim", "PROD_pim"):
    R["ok_" + t] = (R.syn < 0) == (R["gap_" + t] > 0)
R.to_csv(os.path.join(DIR_PRIOR, "prior_matched_kits.csv"), index=False)
B = pd.DataFrame(brow); B.to_csv(os.path.join(DIR_PRIOR, "tmc_vs_product_kits.csv"), index=False)

wp = lambda d: (wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else 1.0)
L = ["# matched prior correction and TMC rule vs product (inference only)\n",
     "Same opinions and checkpoints as kits/prior_corrected.md (all saved TMC-rule seeds per kit, seed-averaged per held-out unit; "
     f"re-inference matches the saved fused posterior to {U.chk.max():.1e}). pi = add-one class frequencies of the fold's training units.",
     "Heads were trained with loss weights ~ pi^(-1/2), so each head posterior carries ~pi^(1/2); the matched correction divides the combined opinion by pi^(M/2-1) "
     "(identity when M = 2). Gap = rule F1 - Equal-Att F1.\n",
     f"Cattle kits with M = 2: {int((R[R.cattle].M == 2).sum())} of 15 (MmCows 3, UFRO-Collar 7); human kits with M = 2: {int((R[~R.cattle].M == 2).sum())} of 36.\n",
     "## Task A: matched prior correction\n",
     "| Kits | Rule | Mean F1 change vs DS | Kits better / worse than DS | Wilcoxon p (kits) | Sign rule right | Spearman(Syn, gap) |",
     "|---|---|---|---|---|---|---|"]
for nm, S in (("cattle (15)", R[R.cattle]), ("cattle, M > 2 only (%d)" % int((R[R.cattle].M > 2).sum()), R[R.cattle & (R.M > 2)]),
              ("human (36)", R[~R.cattle]), ("all (51)", R)):
    L.append(f"| {nm} | DS (paper) | 0 | -- | -- | {int(S.ok_DS.sum())} | {spearmanr(S.syn, S.gap_DS)[0]:.2f} |")
    for k, nk in (("PROD", "PROD (no correction)"), ("DS_pim", "DS/pi_m"), ("PROD_pim", "PROD/pi_m")):
        d = S["d_" + k].values
        L.append(f"| {nm} | {nk} | {d.mean():+.4f} | {int((d > 1e-9).sum())} / {int((d < -1e-9).sum())} | {wp(d):.3f} | {int(S['ok_' + k].sum())} | "
                 f"{spearmanr(S.syn, S['gap_' + k])[0]:.2f} |")
L += ["", "For reference (full correction pi^(M-1)): DS/pi cattle -0.186, human -0.112; PROD/pi cattle -0.129, human -0.028.", "",
      "## Task B: how close the TMC rule is to the idealised product\n",
      "Clean test windows; u_m = K / S_m of each TMC-rule head (all windows x modalities pooled). Agreement = fraction of windows with the same argmax "
      "(window-weighted over all kits, folds and seeds; kit-mean in brackets).\n",
      "| Domain | Windows x modalities | u_m median | u_m P10 | u_m P90 | TMC = PROD (Late) | TMC = LAvg | PROD = LAvg |", "|---|---|---|---|---|---|---|---|"]
for dom in ("cattle", "human"):
    u = np.concatenate(U_all[dom]); b = B[B.dom == dom]; km = b.groupby(["ds", "kit"]).mean(numeric_only=True)
    w = lambda c: (b[c] * b.n).sum() / b.n.sum()
    L.append(f"| {dom} | {len(u):,} | {np.median(u):.3f} | {np.percentile(u, 10):.3f} | {np.percentile(u, 90):.3f} | {w('agree_prod'):.3f} ({km.agree_prod.mean():.3f}) | "
             f"{w('agree_lavg'):.3f} ({km.agree_lavg.mean():.3f}) | {w('prod_lavg'):.3f} ({km.prod_lavg.mean():.3f}) |")
L += ["", "Per-kit TMC = PROD agreement, cattle: min %.3f, max %.3f; human: min %.3f, max %.3f." % (
    B[B.dom == "cattle"].groupby("kit").agree_prod.mean().min(), B[B.dom == "cattle"].groupby("kit").agree_prod.mean().max(),
    B[B.dom == "human"].groupby(["ds", "kit"]).agree_prod.mean().min(), B[B.dom == "human"].groupby(["ds", "kit"]).agree_prod.mean().max()), ""]
open(os.path.join(DIR_PRIOR, "prior_matched_and_tmc.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
