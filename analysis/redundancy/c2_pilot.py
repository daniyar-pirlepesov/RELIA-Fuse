"""Task C2: pilot-size Syn. For each cattle dataset, draw k animals (k = 3, 4, 5; NDRAW draws each, same draw for all kits of the
dataset), refit the paper's HistGBM models (200 iter, lr 0.08, 31 leaves, balanced weights) leave-one-animal-out within those k
animals only, and compute Syn_k = mean over the k held-out animals of [macro-F1(joint) - macro-F1(product of single-sensor posteriors)].
usage: py c2_pilot.py <mmcows|ufro|arm20c|arm20e> [ndraw]   -> redundancy/c2_pilot_<ds>.csv (appends; resumes)"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, time
ds = sys.argv[1]; NDRAW = int(sys.argv[2]) if len(sys.argv) > 2 else 20
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score

KITS = pd.read_csv(RELIA_ROOT + r"\kits\kits53_export.csv"); KITS = KITS[KITS.ds == ds].kit.tolist()
if ds.startswith("arm20"):
    MOD = {"arm20c": ("Arm20c", {"cacc": ["mx", "my", "mz", "sx", "sy", "sz"], "gnss": ["DtWP", "speed", "error"]}),
           "arm20e": ("Arm20e", {"eacc": ["mx", "my", "mz", "s1x", "s1y", "s1z", "s2x", "s2y", "s2z"], "gnss": ["DtWP", "speed", "error"]})}[ds]
    T = pd.read_csv(os.path.join(RELIA_ROOT + r"\kits\arm20\raw", f"{MOD[0]}_Acc_GNSS_features.csv"))
    y, g = T.label.values, T.animal.values
    X = {m: T[c].values.astype(np.float32) for m, c in MOD[1].items()}
else:
    os.environ["DS"] = ds
    sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
    from paths import ROOT
    from gen_feats import gen_features
    W = np.load(os.path.join(ROOT, "data", "uf", "windows.npz") if ds == "ufro" else os.path.join(ROOT, "data", "windows", "labelled_s10.npz"))
    y, g = W["y"], W["cow"]
    mods = sorted(set(sum([k.split(",") for k in KITS], [])))
    X = {}
    for m in mods:
        Wd = {k: W[k] for k in [m, m + "_m"] + ([m + "_age"] if m + "_age" in W.files else [])}
        X[m] = gen_features(Wd, [m])
CL = np.unique(y); AN = np.unique(g)
out = RELIA_ROOT + rf"\redundancy\c2_pilot_{ds}.csv"
done = set()
if os.path.exists(out):
    D = pd.read_csv(out); done = set(zip(D.k, D.draw))


def mf1(yy, pp):
    return float(f1_score(yy, pp, average="macro", labels=np.unique(yy), zero_division=0))


def fit_oof(Xk, keep):
    P = {}; t0 = time.process_time()
    for a in keep:
        tr, te = np.isin(g, keep) & (g != a), g == a
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
        clf.fit(Xk[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        p = np.full((te.sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(Xk[te]); P[a] = p
    return P, time.process_time() - t0, 0


for k in (3, 4, 5):
    for d in range(NDRAW):
        if (k, d) in done:
            continue
        keep = np.sort(np.random.default_rng(10000 * k + d).choice(AN, k, replace=False))
        w0 = time.time()
        single = {m: fit_oof(X[m], keep) for m in X if any(m in kk.split(",") for kk in KITS)}
        recs = []
        for kit in KITS:
            S = kit.split(",")
            Pj, tj, _ = fit_oof(np.concatenate([X[m] for m in S], 1), keep)
            dc = []
            for a in keep:
                te = g == a
                lp = sum(np.log(np.clip(single[m][0][a], 1e-6, 1)) for m in S)
                dc.append(mf1(y[te], CL[Pj[a].argmax(1)]) - mf1(y[te], CL[lp.argmax(1)]))
            recs.append(dict(ds=ds, kit=kit, k=k, draw=d, animals="|".join(map(str, keep)), syn_k=float(np.mean(dc)),
                             cpu_s=tj + sum(single[m][1] for m in S)))
        pd.DataFrame(recs).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(ds, k, d, round(time.time() - w0, 1), "s wall", flush=True)
