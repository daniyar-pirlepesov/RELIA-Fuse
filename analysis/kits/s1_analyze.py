"""Step 1: prior-corrected Dempster / product rule from saved per-modality opinions (inference only).

Rules (all from the same per-modality Dirichlet opinions of the trained TMC-rule network):
  DS      reduced Dempster rule exactly as in TMC (model._ds_combine) -> projected probability alpha/S   (= the paper's TMC rule)
  DS_pc   DS probability / pi^(M-1), renormalised
  PROD    product of expected probabilities alpha_m/S_m (Bayesian product rule)
  PROD_pc PROD / pi^(M-1), renormalised  (the Bayes posterior under conditional independence)
pi = class frequencies of the TRAINING cows of that fold (test and validation cows excluded, as in train.py), add-one smoothed.
M = number of modalities in the kit.
Outputs: kits/prior_corrected_per_unit.csv, kits/prior_corrected_kits.csv, kits/prior_corrected.md
"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, binomtest
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
from metrics import macro_f1

ROOT = RELIA_ROOT + r"\IF_fusion"
DIR_KITS = RELIA_ROOT + r"\kits"
SUBS = {"mmcows": None, "pamap2": "p2", "mhealth": "mh", "dsads": "ds", "wisdm": "wi", "ufro": "uf"}
FULL = {"mmcows": "imu,head,baro,uwb,ntemp,ankle,cbt,thi", "pamap2": "hand,chest,ankle,hr,temp", "mhealth": "chest,ecg,ankle,arm",
        "dsads": "torso,rarm,larm,rleg,lleg", "wisdm": "pacc,pgyr,wacc,wgyr", "ufro": "bacc,bgyr,bori,macc,mgyr,mmag"}
_W = {}


def yc(ds):
    if ds not in _W:
        s = SUBS[ds]
        z = np.load(os.path.join(ROOT, "data", s, "windows.npz") if s else os.path.join(ROOT, "data", "windows", "labelled_s10.npz"))
        _W[ds] = (z["y"], z["cow"])
    return _W[ds]


def ds_combine(A):
    K = A.shape[-1]
    S = A.sum(-1, keepdims=True); b, u = (A - 1) / S, K / S
    bF, uF = b[:, 0], u[:, 0]
    for i in range(1, A.shape[1]):
        b2, u2 = b[:, i], u[:, i]
        C = bF.sum(-1, keepdims=True) * b2.sum(-1, keepdims=True) - (bF * b2).sum(-1, keepdims=True)
        den = np.clip(1 - C, 1e-6, None)
        bF = (bF * b2 + bF * u2 + b2 * uF) / den
        uF = uF * u2 / den
    a = bF * (K / np.clip(uF, 1e-6, None)) + 1
    return a / a.sum(-1, keepdims=True)


def norm_log(lp):
    lp = lp - lp.max(-1, keepdims=True); p = np.exp(lp); return p / p.sum(-1, keepdims=True)


def unit_f1(ds, v, kit):
    rd = "runs_" + SUBS[ds] if SUBS[ds] else "runs"
    kt = "" if kit == FULL[ds] else "_K" + kit.replace(",", "-")
    out = {}
    for f in glob.glob(os.path.join(ROOT, rd, f"{v}{kt}_lf1.0_f*_s*", "summary.json")):
        if "_smoke" in f:
            continue
        j = json.load(open(f)); out.setdefault(j["fold"], []).append(j["test_f1"])
    return {k: float(np.mean(x)) for k, x in out.items()}


if __name__ == "__main__":
    K51 = pd.read_csv(os.path.join(ROOT, "results_red", "syn_ci.csv"))
    rows = []
    for _, r in K51.iterrows():
        kitn = "-".join(FULL[r.ds].split(",")) if r.kit == FULL[r.ds] else r.kit.replace(",", "-")
        files = sorted(glob.glob(os.path.join(DIR_KITS, "opinions", f"{r.ds}__{kitn}__tmc__f*_s*.npz")))
        if not files:
            print("MISSING opinions", r.ds, r.kit); continue
        y_all, cow = yc(r.ds); NG = int(cow.max()) + 1
        for fpath in files:
            z = np.load(fpath)
            A, y, f, s = z["alpha_m"].astype(np.float64), z["y"], int(z["fold"]), int(z["seed"])
            M, K = A.shape[1], A.shape[2]
            tr = (cow != f) & (cow != (f + 1) % NG)
            pi = (np.bincount(y_all[tr], minlength=K) + 1.0); pi = pi / pi.sum()
            pDS = ds_combine(A)
            lprod = np.log(A / A.sum(-1, keepdims=True)).sum(1)
            P = {"DS": pDS, "DS_pc": norm_log(np.log(np.clip(pDS, 1e-12, 1)) - (M - 1) * np.log(pi)),
                 "PROD": norm_log(lprod), "PROD_pc": norm_log(lprod - (M - 1) * np.log(pi))}
            # self-calibrated prior: the heads' own average opinion on the VALIDATION cow (no labels used)
            vf = fpath.replace("opinions", "opinions_val")
            if os.path.exists(vf):
                Av = np.load(vf)["alpha_m"].astype(np.float64)
                qm = (Av / Av.sum(-1, keepdims=True)).mean(0)          # (M,K)
                qbar = qm.mean(0)
                P["DS_q"] = norm_log(np.log(np.clip(pDS, 1e-12, 1)) - (M - 1) * np.log(qbar))
                P["PROD_q"] = norm_log(lprod - (M - 1) * np.log(qbar))
                P["PROD_qm"] = norm_log(lprod - np.log(qm).sum(0) + np.log(pi))
            row = dict(ds=r.ds, kit=r.kit, fold=f, seed=s, M=M, saved=z["test_f1"].item(), chk=float(np.abs(pDS - z["p_saved"]).max()))
            for k, p in P.items():
                row[k] = macro_f1(y, p.argmax(1))
                row["nll_" + k] = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-8, 1)).mean())
            rows.append(row)
    U = pd.DataFrame(rows)
    print("max |p_DS(numpy) - p_saved| =", U.chk.max(), "| max |F1_DS - saved F1| =", (U.DS - U.saved).abs().max())
    U.to_csv(os.path.join(DIR_KITS, "prior_corrected_per_unit.csv"), index=False)
    # seed-average per held-out unit, then per kit
    G = U.groupby(["ds", "kit", "fold"]).mean(numeric_only=True).reset_index()
    out = []
    for (ds, kit), g in G.groupby(["ds", "kit"], sort=False):
        E = unit_f1(ds, "equal", kit)
        g = g[g.fold.isin(E)]
        e = np.array([E[k] for k in g.fold])
        d = g.DS_pc.values - g.DS.values
        dp = g.PROD_pc.values - g.DS.values
        rec = dict(ds=ds, kit=kit, cattle=ds in ("mmcows", "ufro"), units=len(g), seeds=int(U[(U.ds == ds) & (U.kit == kit)].seed.nunique()),
                   M=int(g.M.iloc[0]), DS=g.DS.mean(), DS_pc=g.DS_pc.mean(), PROD=g.PROD.mean(), PROD_pc=g.PROD_pc.mean(), equal=e.mean(),
                   d_pc=d.mean(), wins_pc=int((d > 1e-9).sum()), losses_pc=int((d < -1e-9).sum()),
                   p_pc=(wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else 1.0),
                   d_prodpc=dp.mean(), nll_DS=g.nll_DS.mean(), nll_DS_pc=g.nll_DS_pc.mean(), nll_PROD_pc=g.nll_PROD_pc.mean(),
                   gap_old=(g.DS.values - e).mean(), gap_pc=(g.DS_pc.values - e).mean(), gap_prodpc=(g.PROD_pc.values - e).mean())
        if "PROD_q" in g:
            for k in ("DS_q", "PROD_q", "PROD_qm"):
                dq = g[k].values - g.DS.values
                rec[k] = g[k].mean(); rec["d_" + k] = dq.mean(); rec["wins_" + k] = int((dq > 1e-9).sum())
                rec["losses_" + k] = int((dq < -1e-9).sum())
                rec["p_" + k] = wilcoxon(dq).pvalue if np.any(np.abs(dq) > 1e-12) else 1.0
                rec["gap_" + k] = (g[k].values - e).mean(); rec["nll_" + k] = g["nll_" + k].mean()
        out.append(rec)
    R = pd.DataFrame(out).merge(K51[["ds", "kit", "syn", "round"]], on=["ds", "kit"])
    for t in ("old", "pc", "prodpc", "DS_q", "PROD_q", "PROD_qm"):
        if "gap_" + t in R:
            R["ok_" + t] = (R.syn < 0) == (R["gap_" + t] > 0)
    R.to_csv(os.path.join(DIR_KITS, "prior_corrected_kits.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string())
    for name, S in (("cattle", R[R.cattle]), ("human", R[~R.cattle]), ("all", R)):
        print(f"{name}: kits {len(S)} | DS_pc>DS in {int((S.d_pc > 0).sum())} kits, mean d {S.d_pc.mean():+.4f} | PROD_pc-DS {S.d_prodpc.mean():+.4f} "
              f"| sign rule old {int(S.ok_old.sum())} pc {int(S.ok_pc.sum())} prodpc {int(S.ok_prodpc.sum())} "
              f"| Spearman(syn,gap) old {spearmanr(S.syn, S.gap_old)[0]:.2f} pc {spearmanr(S.syn, S.gap_pc)[0]:.2f}")
        for k in ("DS_q", "PROD_q", "PROD_qm"):
            if "d_" + k in S:
                print(f"   {k}: better than DS in {int((S['d_' + k] > 0).sum())}/{len(S)} kits, mean d {S['d_' + k].mean():+.4f}, "
                      f"median d {S['d_' + k].median():+.4f}, cow-level wins/losses {int(S['wins_' + k].sum())}/{int(S['losses_' + k].sum())}, "
                      f"sign rule {int(S['ok_' + k].sum())}, Spearman {spearmanr(S.syn, S['gap_' + k])[0]:.2f}, NLL {S['nll_' + k].mean():.3f} vs DS {S.nll_DS.mean():.3f}")
