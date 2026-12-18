"""GBM baseline (window features + HistGBM, models from run_gbm.py) on clean, M1-M5 (data/scen) and M6
(data/scen_m6), with Gain@90 under both class-set rules (see eval_all.py). Writes results/evalGBM_metrics.csv."""
import os, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import balanced_accuracy_score
from data import ROOT, WINDOWS, SCEN, SCEN_M6
from metrics import macro_f1, ece, nll, risk_coverage, coverage_by_class
from feats import window_features
from gen_scenarios import SEVS, SEEDS

Z = np.load(WINDOWS)
cow, yall = Z["cow"], Z["y"]
rows = []
out = os.path.join(ROOT, "results", "evalGBM_metrics.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
for f in range(int(cow.max()) + 1):
    t = time.time()
    clf = joblib.load(os.path.join(ROOT, "runs", "gbm", f"gbm_f{f}.joblib"))
    y = yall[cow == f]
    sets = [("clean", 0.0, 0, None)] + [(sc, sev, sd, os.path.join(SCEN_M6 if sc == "M6" else SCEN, f"{sc}_{sev}_s{sd}_C{f}.npz"))
                                        for sc in ("M1", "M2", "M3", "M4", "M5", "M6") for sev in SEVS for sd in SEEDS]
    for sc, sev, sd, path in sets:
        if path is None:
            X = {k: Z[k][cow == f] for k in Z.files if k not in ("cow", "end", "y")}
        else:
            z = np.load(path); X = {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}
        p = clf.predict_proba(window_features(X)); pr = p.argmax(1)
        rn = risk_coverage(p, y, None, covs=(0.9, 0.7)); ro = risk_coverage(p, y, None, covs=(0.9, 0.7), fixed_labels=False)
        cbc = coverage_by_class(p, y, None, 0.9, K=p.shape[1])
        rows.append(dict(method="gbm", fold=f, model_seed=0, scenario=sc, severity=sev, seed=sd, macro_f1=macro_f1(y, pr),
                         bacc=float(balanced_accuracy_score(y, pr)), ece=ece(p, y), nll=nll(p, y), rc90_subset=ro[0.9], rc90=rn[0.9],
                         rc70_subset=ro[0.7], rc70=rn[0.7], **{f"cov90_c{k}": cbc[k] for k in range(len(cbc))}))
    pd.DataFrame(rows).to_csv(out, index=False)
    print("fold", f, round(time.time() - t), "s", flush=True)
