"""Theory-derived synergy index of a sensor kit (exploratory, defined after the pre-registered index failed).

Proposition 1 (manuscript): with conditionally independent modalities and calibrated modality posteriors, Dempster
combination of Bayesian opinions equals the product rule, i.e. the Bayes posterior. Any rule that only sees the
modality posteriors (Dempster, TMC, late fusion) cannot exploit cross-modal interactions; joint (attention) fusion can.
So the gap between the two should shrink as the kit's *synergy* grows:
    Syn(S) = F(joint feature model on all of S) - F(product of single-modality feature-model posteriors).
Both terms come from leave-one-group-out HistGBM models; no fusion network is involved.

usage: DS=<ds> python synergy.py "kit1" "kit2" ...   -> appends to results_red/synergy.csv"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from paths import ROOT
from metrics import macro_f1
from model import DS, SUB
from gen_feats import gen_features

W = dict(np.load(os.path.join(ROOT, "data", SUB, "windows.npz") if SUB else os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
y, g = W["y"], W["cow"]
NG = int(g.max()) + 1
CL = np.unique(y)
OD = os.path.join(ROOT, "results_red")


def oof_proba(mods):
    f = os.path.join(OD, f"oof_{DS}_{'-'.join(mods)}.npy")
    if os.path.exists(f):
        return np.load(f)
    X = gen_features(W, mods)
    P = np.zeros((len(y), len(CL)))
    for c in range(NG):
        tr, te = g != c, g == c
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
        clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        p = np.full((te.sum(), len(CL)), 1e-6)
        p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(X[te])
        P[te] = p
    np.save(f, P)
    return P


def f1_groups(P):
    pred = CL[P.argmax(1)]
    return float(np.mean([macro_f1(y[g == c], pred[g == c]) for c in range(NG)]))


rows = []
for kit in sys.argv[1:]:
    S = kit.split(",")
    Pj = oof_proba(S)
    Ps = [oof_proba([m]) for m in S]
    logprod = sum(np.log(np.clip(p, 1e-6, 1)) for p in Ps)
    mean = sum(Ps) / len(Ps)
    Fj, Fp, Fmean = f1_groups(Pj), f1_groups(logprod), f1_groups(mean)
    rows.append(dict(ds=DS, kit=kit, F_joint=Fj, F_product=Fp, F_mean=Fmean, synergy=Fj - Fp))
    print(rows[-1], flush=True)
f = os.path.join(OD, "synergy.csv")
pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
