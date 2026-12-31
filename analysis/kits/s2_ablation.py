"""Step 2: which kit statistic predicts the Dempster-minus-attention gap? (CPU, no training)

Outcome: seed-averaged gap (TMC rule - Equal-Att clean macro-F1) from results_red/syn_ci.csv (51 kits).
Predictors (all from out-of-group feature models, no fusion network):
 a Syn_F1_GBM     F1(joint GBM) - F1(product of single GBM posteriors)            [paper]
 b Syn_LL_GBM     LL(product) - LL(joint), log-loss per window, GBM               (positive = joint better, like Syn)
 b2 Syn_LL_GBM_pc same with the product divided by pi^(M-1) (Bayes product under conditional independence)
 c Syn_F1_LR      as (a) with logistic regression
 c2 Syn_LL_LR     as (b) with logistic regression
 d M              number of modalities
 e rho            mean single-modality F1 / joint F1 (the failed pre-registered index)
 f best_single    best single-modality F1
 f2 C             joint F1 - best single F1
 g redundancy     mean pairwise agreement of single-modality GBM argmax predictions
 h rate_div       log10(max/min sampling period) of the kit
All F1 and LL are computed per held-out group and averaged, as in synergy.py.
For every predictor: Spearman with the gap (all 51, cattle 15, human 36, rounds 2-5 = 35 kits predicted before results were read: 20 pre-registered + 15 blind),
sign-rule accuracy (zero threshold; only for synergy-type predictors), and leave-one-dataset-out (LODO) shortfall:
threshold and direction fitted on the other datasets (minimising mean shortfall), applied to the held-out dataset.
"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
from metrics import macro_f1

ROOT = RELIA_ROOT + r"\IF_fusion"; OD = os.path.join(ROOT, "results_red"); DIR_KITS = RELIA_ROOT + r"\kits"
SUBS = {"mmcows": None, "pamap2": "p2", "mhealth": "mh", "dsads": "ds", "wisdm": "wi", "ufro": "uf"}
# sampling period (s) of each stream as fed to the models (src/model.py: 1/RATE for high-rate, CTX_S/EXPECTED for low-rate)
PERIOD = {"mmcows": dict(imu=0.1, head=0.1, baro=0.1, uwb=15.0, ntemp=15.0, ankle=60.0, cbt=60.0, thi=60.0),
          "pamap2": dict(hand=0.02, chest=0.02, ankle=0.02, hr=1.0, temp=2.0)}
_W = {}


def yg(ds):
    if ds not in _W:
        s = SUBS[ds]
        z = np.load(os.path.join(ROOT, "data", s, "windows.npz") if s else os.path.join(ROOT, "data", "windows", "labelled_s10.npz"))
        _W[ds] = (z["y"], z["cow"])
    return _W[ds]


def per_group(fn, y, g):
    return float(np.mean([fn(g == c) for c in np.unique(g)]))


def stats(ds, kit, src):
    y, g = yg(ds); CL = np.unique(y); yi = np.searchsorted(CL, y); S = kit.split(",")
    ld = lambda mods: np.clip(np.load(os.path.join(src, f"oof_{ds}_{'-'.join(mods)}.npy")), 1e-6, 1)
    Pj = ld(S); Pj = Pj / Pj.sum(1, keepdims=True)
    Ps = [ld([m]) for m in S]; Ps = [p / p.sum(1, keepdims=True) for p in Ps]
    lp = sum(np.log(p) for p in Ps)
    # leave-one-group-out training prior for each held-out group
    lpc = lp.copy()
    for c in np.unique(g):
        pi = np.bincount(yi[g != c], minlength=len(CL)) + 1.0; pi /= pi.sum()
        lpc[g == c] -= (len(S) - 1) * np.log(pi)
    def nrm(l):
        l = l - l.max(1, keepdims=True); p = np.exp(l); return p / p.sum(1, keepdims=True)
    Pp, Ppc = nrm(lp), nrm(lpc)
    f1 = lambda P: per_group(lambda m: macro_f1(y[m], CL[P[m].argmax(1)]), y, g)
    ll = lambda P: per_group(lambda m: -np.log(P[m][np.arange(m.sum()), yi[m]]).mean(), y, g)
    Fj, Fp = f1(Pj), f1(Pp)
    Fs = [f1(p) for p in Ps]
    out = dict(Fj=Fj, Fp=Fp, Syn_F1=Fj - Fp, Syn_LL=ll(Pp) - ll(Pj), Syn_LL_pc=ll(Ppc) - ll(Pj), Fpc=f1(Ppc),
               rho=np.mean(Fs) / Fj, best_single=max(Fs), C=Fj - max(Fs))
    preds = [p.argmax(1) for p in Ps]
    out["redundancy"] = float(np.mean([(a == b).mean() for a, b in itertools.combinations(preds, 2)]))
    return out


def shortfall(R, choose_D):
    best = np.maximum(R.tmc, R.equal)
    return float((best - np.where(choose_D, R.tmc, R.equal)).mean())


def lodo(R, x):
    """fit threshold t and direction s on the other datasets: choose Dempster iff s*(x - t) < 0; mean shortfall on held-out."""
    sf = []
    for d in R.ds.unique():
        tr, te = R[R.ds != d], R[R.ds == d]
        xs = np.sort(x[tr.index].unique()); cands = np.concatenate([[xs[0] - 1], (xs[1:] + xs[:-1]) / 2, [xs[-1] + 1]])
        best = None
        for s in (1, -1):
            for t in cands:
                v = shortfall(tr, s * (x[tr.index] - t) < 0)
                if best is None or v < best[0] - 1e-12:
                    best = (v, s, t)
        _, s, t = best
        sf += list(np.maximum(te.tmc, te.equal) - np.where(s * (x[te.index] - t) < 0, te.tmc, te.equal))
    return float(np.mean(sf))


if __name__ == "__main__":
    R = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(OD, "syn_ci.csv"))
    SUF = sys.argv[2] if len(sys.argv) > 2 else ""
    R["cattle"] = R.ds.isin(["mmcows", "ufro"]); R["predicted"] = R["round"].isin([2, 3, 4, 5])
    rows = []
    have_lr = True
    for _, r in R.iterrows():
        a = stats(r.ds, r.kit, OD)
        rec = dict(Syn_F1_GBM=a["Syn_F1"], Syn_LL_GBM=a["Syn_LL"], Syn_LL_GBM_pc=a["Syn_LL_pc"], F1_prod_pc_GBM=a["Fpc"],
                   rho=a["rho"], best_single=a["best_single"], C=a["C"], redundancy=a["redundancy"])
        try:
            b = stats(r.ds, r.kit, os.path.join(DIR_KITS, "lr_oof"))
            rec.update(Syn_F1_LR=b["Syn_F1"], Syn_LL_LR=b["Syn_LL"])
        except FileNotFoundError:
            have_lr = False
            rec.update(Syn_F1_LR=np.nan, Syn_LL_LR=np.nan)
        S = r.kit.split(","); rec["M"] = len(S)
        per = PERIOD.get(r.ds)
        rec["rate_div"] = float(np.log10(max(per[m] for m in S) / min(per[m] for m in S))) if per else 0.0
        rows.append(rec)
    R = pd.concat([R, pd.DataFrame(rows)], axis=1)
    assert np.allclose(R.Syn_F1_GBM, R.syn, atol=1e-9), "Syn reproduction failed"
    R.to_csv(os.path.join(DIR_KITS, f"synergy_ablation_kits{SUF}.csv"), index=False)
    preds = ["Syn_F1_GBM", "Syn_LL_GBM", "Syn_LL_GBM_pc", "Syn_F1_LR", "Syn_LL_LR", "M", "rho", "best_single", "C", "redundancy", "rate_div"]
    signable = {"Syn_F1_GBM", "Syn_LL_GBM", "Syn_LL_GBM_pc", "Syn_F1_LR", "Syn_LL_LR", "C"}
    out = []
    for p in preds:
        if R[p].isna().any():
            continue
        rec = dict(predictor=p)
        for nm, S in (("all", R), ("cattle", R[R.cattle]), ("human", R[~R.cattle]), ("predicted", R[R.predicted])):
            if S[p].nunique() > 1:
                rho, pv = spearmanr(S[p], S.gap); rec[f"rho_{nm}"] = rho; rec[f"p_{nm}"] = pv
            else:
                rec[f"rho_{nm}"] = np.nan; rec[f"p_{nm}"] = np.nan
            if p in signable:
                rec[f"sign_{nm}"] = int(((S[p] < 0) == (S.gap > 0)).sum()); rec[f"n_{nm}"] = len(S)
                rec[f"shortfall0_{nm}"] = shortfall(S, S[p] < 0)
        rec["lodo_shortfall_all"] = lodo(R, R[p])
        out.append(rec)
    A = pd.DataFrame(out)
    # LODO restricted to cattle datasets (fit on the other cattle farm only)
    C = R[R.cattle].reset_index(drop=True)
    A["lodo_shortfall_cattle"] = [lodo(C, C[p]) if C[p].nunique() > 1 else np.nan for p in A.predictor]
    A["ref_always_D_all"] = shortfall(R, np.ones(len(R), bool)); A["ref_always_A_all"] = shortfall(R, np.zeros(len(R), bool))
    A.to_csv(os.path.join(DIR_KITS, f"synergy_ablation{SUF}.csv"), index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
    print(A.round(3).to_string())
    print("LR available:", have_lr)
    print("always Dempster / attention shortfall all:", round(shortfall(R, np.ones(len(R), bool)), 4), round(shortfall(R, np.zeros(len(R), bool)), 4))
    Cc = R[R.cattle]
    print("cattle: always D / A:", round(shortfall(Cc, np.ones(len(Cc), bool)), 4), round(shortfall(Cc, np.zeros(len(Cc), bool)), 4))

