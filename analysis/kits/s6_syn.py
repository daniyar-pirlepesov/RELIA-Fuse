"""Step 6a: Syn and Ind for the Arm20 kits (third farm), BEFORE any fusion model is trained.
Same definitions and settings as src/synergy.py: leave-one-animal-out HistGBM (200 iter, lr 0.08, 31 leaves, balanced weights),
macro-F1 per held-out animal (classes present in that animal), averaged over animals.
  Syn = F(joint) - F(product of single-sensor posteriors);  Ind = F(product) - F(mean of posteriors).
Modalities are the real sensors: collar accelerometer (6 features), ear-tag accelerometer (9), collar GNSS (3: DtWP, speed, EHPE).
Writes kits/arm20/synergy_arm20.csv and the out-of-animal posteriors kits/arm20/oof_<ds>_<mods>.npy."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score

D = RELIA_ROOT + r"\kits\arm20"
SETS = {"arm20c": ("Arm20c", {"cacc": ["mx", "my", "mz", "sx", "sy", "sz"], "gnss": ["DtWP", "speed", "error"]}),
        "arm20e": ("Arm20e", {"eacc": ["mx", "my", "mz", "s1x", "s1y", "s1z", "s2x", "s2y", "s2z"], "gnss": ["DtWP", "speed", "error"]})}


def mf1(y, p):
    return float(f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0))


rows = []
for ds, (fn, MOD) in SETS.items():
    T = pd.read_csv(os.path.join(D, "raw", f"{fn}_Acc_GNSS_features.csv"))
    y, g = T.label.values, T.animal.values; CL = np.unique(y); A = np.unique(g)

    def oof(mods):
        f = os.path.join(D, f"oof_{ds}_{'-'.join(mods)}.npy")
        if os.path.exists(f):
            return np.load(f)
        X = T[sum([MOD[m] for m in mods], [])].values.astype(np.float32)
        P = np.zeros((len(y), len(CL)))
        for a in A:
            tr, te = g != a, g == a
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
            clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            p = np.full((te.sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(X[te]); P[te] = p
        np.save(f, P)
        return P

    S = list(MOD)
    Pj = oof(S); Ps = [oof([m]) for m in S]
    lp = sum(np.log(np.clip(p, 1e-6, 1)) for p in Ps); mean = sum(Ps) / len(Ps)
    F = lambda P: np.mean([mf1(y[g == a], CL[P[g == a].argmax(1)]) for a in A])
    per = lambda P: np.array([mf1(y[g == a], CL[P[g == a].argmax(1)]) for a in A])
    d = per(Pj) - per(lp)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(d), (5000, len(d))); bm = d[idx].mean(1)
    rec = dict(ds=ds, kit=",".join(S), animals=len(A), windows=len(y), F_joint=F(Pj), F_product=F(lp), F_mean=F(mean),
               syn=F(Pj) - F(lp), syn_lo=np.percentile(bm, 2.5), syn_hi=np.percentile(bm, 97.5), ind=F(lp) - F(mean))
    rec.update({f"F_single_{m}": F(p) for m, p in zip(S, Ps)})
    rows.append(rec)
    print(rec, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(D, "synergy_arm20.csv"), index=False)
