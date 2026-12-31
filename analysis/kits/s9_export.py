"""Export tables for the paper (53 kits; ablation with 17 cattle kits; round summaries)."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
sys.path.insert(0, RELIA_ROOT + r"\kits")
from s2_ablation import shortfall, lodo

V = RELIA_ROOT + r"\kits"
A51 = pd.read_csv(os.path.join(V, "synergy_ablation_kits_all.csv"))  # 51 kits, final gaps, all predictors (written by: s2_ablation.py <gaps.csv> _all)
SY = pd.read_csv(RELIA_ROOT + r"\IF_fusion\results_red\synergy.csv").drop_duplicates(["ds", "kit"], keep="last")
A51 = A51.merge(SY[["ds", "kit", "F_product", "F_mean"]], on=["ds", "kit"], how="left"); A51["ind"] = A51.F_product - A51.F_mean
LV = pd.concat([pd.read_csv(RELIA_ROOT + r"\IF_fusion\results_red\rule_test_cattle_r4.csv")[["kit", "lavg"]].assign(ds="mmcows"),
                pd.read_csv(RELIA_ROOT + r"\IF_fusion\results_red\rule_test_ufro_full.csv")[["kit", "lavg"]].assign(ds="ufro")])
A51 = A51.merge(LV, on=["ds", "kit"], how="left")
# LAvg for the human kits that have it (DSADS, WISDM, seed 0)
import glob, json
FULL = {"dsads": "torso,rarm,larm,rleg,lleg", "wisdm": "pacc,pgyr,wacc,wgyr"}
for i, r in A51[A51.ds.isin(["dsads", "wisdm"])].iterrows():
    rd = {"dsads": "runs_ds", "wisdm": "runs_wi"}[r.ds]; kt = "" if r.kit == FULL[r.ds] else "_K" + r.kit.replace(",", "-")
    fs = [json.load(open(f))["test_f1"] for f in glob.glob(os.path.join(RELIA_ROOT + r"\IF_fusion", rd, f"lavg{kt}_lf1.0_f*_s0", "summary.json"))]
    if fs:
        A51.loc[i, "lavg"] = np.mean(fs)

# Arm20 rows: predictors from the Arm20 out-of-animal posteriors
AK = pd.read_csv(os.path.join(V, "arm20", "arm20_kits.csv"))
SA = pd.read_csv(os.path.join(V, "arm20", "synergy_arm20.csv"))
MOD = {"arm20c": ("Arm20c", {"cacc": ["mx", "my", "mz", "sx", "sy", "sz"], "gnss": ["DtWP", "speed", "error"]}, 1.70),
       "arm20e": ("Arm20e", {"eacc": ["mx", "my", "mz", "s1x", "s1y", "s1z", "s2x", "s2y", "s2z"], "gnss": ["DtWP", "speed", "error"]}, 1.80)}
rows = []
for _, k in AK.iterrows():
    fn, M, rdiv = MOD[k.ds]
    T = pd.read_csv(os.path.join(V, "arm20", "raw", f"{fn}_Acc_GNSS_features.csv"))
    y, g = T.label.values, T.animal.values; CL = np.unique(y); yi = np.searchsorted(CL, y); S = list(M)
    mf = lambda P: np.mean([f1_score(y[g == a], CL[P[g == a].argmax(1)], average="macro", labels=np.unique(y[g == a]), zero_division=0) for a in np.unique(g)])
    ll = lambda P: np.mean([-np.log(P[g == a][np.arange((g == a).sum()), yi[g == a]]).mean() for a in np.unique(g)])
    nrm = lambda l: (lambda e: e / e.sum(1, keepdims=True))(np.exp(l - l.max(1, keepdims=True)))
    def oof_lr(mods):
        X = T[sum([M[m] for m in mods], [])].values; P = np.zeros((len(y), len(CL)))
        for a in np.unique(g):
            c = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced")).fit(X[g != a], y[g != a])
            p = np.full(((g == a).sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, c.classes_)] = c.predict_proba(X[g == a]); P[g == a] = p
        return P
    out = {}
    for name, ld in (("GBM", lambda mods: np.load(os.path.join(V, "arm20", f"oof_{k.ds}_{'-'.join(mods)}.npy"))), ("LR", oof_lr)):
        Pj = np.clip(ld(S), 1e-6, 1); Pj /= Pj.sum(1, keepdims=True)
        Ps = [np.clip(ld([m]), 1e-6, 1) for m in S]; Ps = [p / p.sum(1, keepdims=True) for p in Ps]
        lp = sum(np.log(p) for p in Ps); Pp = nrm(lp)
        out[f"Syn_F1_{name}"] = mf(Pj) - mf(Pp); out[f"Syn_LL_{name}"] = ll(Pp) - ll(Pj)
        if name == "GBM":
            lpc = lp.copy()
            for a in np.unique(g):
                pi = np.bincount(yi[g != a], minlength=len(CL)) + 1.0; pi /= pi.sum(); lpc[g == a] -= (len(S) - 1) * np.log(pi)
            out["Syn_LL_GBM_pc"] = ll(nrm(lpc)) - ll(Pj)
            Fs = [mf(p) for p in Ps]
            out.update(rho=np.mean(Fs) / mf(Pj), best_single=max(Fs), C=mf(Pj) - max(Fs),
                       redundancy=float(np.mean([(a.argmax(1) == b.argmax(1)).mean() for a, b in itertools.combinations(Ps, 2)])))
    s = SA[SA.ds == k.ds].iloc[0]
    rows.append(dict(ds=k.ds, kit=k.kit, round=6, syn=k.syn, syn_lo=k.syn_lo, syn_hi=k.syn_hi, gap=k.gap, gap_lo=k.gap_lo, gap_hi=k.gap_hi,
                     seeds=k.seeds, tmc=k.tmc, equal=k.equal, lavg=k.lavg, ind=k.ind, M=2, rate_div=rdiv, **out))
    assert abs(out["Syn_F1_GBM"] - k.syn) < 1e-9
A = pd.concat([A51, pd.DataFrame(rows)], ignore_index=True)
A["cattle"] = A.ds.isin(["mmcows", "ufro", "arm20c", "arm20e"]); A["predicted"] = A["round"].isin([2, 3, 4, 5, 6])
A["farm"] = A.ds.replace({"arm20c": "arm20", "arm20e": "arm20"})
A["sign_right"] = (A.syn < 0) == (A.gap > 0)
A.to_csv(os.path.join(V, "kits53_export.csv"), index=False)

# (1) compact CSV
E = pd.DataFrame(dict(dataset=A.ds, domain=np.where(A.cattle, "cattle", "human"), round=A["round"].astype(int), kit=A.kit, M=A.M, Syn=A.syn,
                      Syn_lo=A.syn_lo, Syn_hi=A.syn_hi, Ind=A.ind, F_dempster=A.tmc, F_attention=A.equal, F_lavg=A.lavg, gap=A.gap,
                      gap_lo=A.gap_lo, gap_hi=A.gap_hi, seeds=A.seeds.astype(int), sign_rule_right=A.sign_right.astype(int)))
E.round(4).to_csv(os.path.join(V, "kits53_compact.csv"), index=False)  # full table stays in kits53_export.csv (read by analysis/pid, analysis/redundancy)
# (2) ablation with 17 cattle kits
preds = ["Syn_F1_GBM", "Syn_LL_GBM", "Syn_LL_GBM_pc", "Syn_F1_LR", "Syn_LL_LR", "M", "rho", "best_single", "C", "redundancy", "rate_div"]
signable = {"Syn_F1_GBM", "Syn_LL_GBM", "Syn_LL_GBM_pc", "Syn_F1_LR", "Syn_LL_LR", "C"}
Cc = A[A.cattle].reset_index(drop=True); Cc["ds"] = Cc.farm
H = A[~A.cattle]
AA = A.copy(); AA["ds"] = AA.farm
out = []
for p in preds:
    r = dict(predictor=p, rho_all=spearmanr(A[p], A.gap)[0], p_all=spearmanr(A[p], A.gap)[1], rho_cattle=spearmanr(Cc[p], Cc.gap)[0],
             p_cattle=spearmanr(Cc[p], Cc.gap)[1], rho_human=spearmanr(H[p], H.gap)[0], rho_predicted=spearmanr(A[A.predicted][p], A[A.predicted].gap)[0])
    if p in signable:
        r.update(sign_all=int(((A[p] < 0) == (A.gap > 0)).sum()), sign_cattle=int(((Cc[p] < 0) == (Cc.gap > 0)).sum()),
                 sf0_all=shortfall(A, A[p] < 0), sf0_cattle=shortfall(Cc, Cc[p] < 0))
    r.update(lodo_all=lodo(AA.reset_index(drop=True), AA.reset_index(drop=True)[p]), lodo_cattle=lodo(Cc, Cc[p]))
    out.append(r)
AB = pd.DataFrame(out); AB.to_csv(os.path.join(V, "synergy_ablation_53kits.csv"), index=False)
pd.set_option("display.width", 250)
print(AB.round(3).to_string())
print("ref always D / A: all", round(shortfall(A, np.ones(len(A), bool)), 4), round(shortfall(A, np.zeros(len(A), bool)), 4),
      "| cattle", round(shortfall(Cc, np.ones(len(Cc), bool)), 4), round(shortfall(Cc, np.zeros(len(Cc), bool)), 4))
# (3) round summaries
for nm, S_ in (("round 6 (Arm20)", A[A["round"] == 6]), ("cattle 17", A[A.cattle]), ("human 36", H), ("all 53", A), ("rounds 2-6, predicted before results were read (22 pre-registered + 15 blind)", A[A.predicted])):
    rs = spearmanr(S_.syn, S_.gap) if len(S_) > 2 else (np.nan, np.nan)
    print(f"{nm}: kits {len(S_)} Spearman {rs[0]:.2f} p {rs[1]:.2g} sign right {int(S_.sign_right.sum())} | shortfall synergy "
          f"{shortfall(S_, S_.syn < 0):.4f} always D {shortfall(S_, np.ones(len(S_), bool)):.4f} always A {shortfall(S_, np.zeros(len(S_), bool)):.4f}")
