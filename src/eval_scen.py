"""Evaluate trained models on clean + all corrupted test sets (identical windows for every method).

usage: python eval_scen.py <run_prefix> [<run_prefix> ...]   e.g. relia_lf1.0 equal_lf1.0 gbm
Writes results/scen_<prefix>.csv: method, fold, scenario, severity, seed, macro_f1, bacc, ece, nll, rc90, rc70
and results/rel_<prefix>.npz with mean reliability per modality per scenario (RELIA variants).
"""
import os, sys, glob, json
import numpy as np, pandas as pd, torch
from paths import ROOT
from metrics import all_metrics
from feats import window_features
from p2_feats import p2_features
from gen_feats import gen_features
from model import DS, SUB, RUNS_DIR, RES_DIR
if DS == "pamap2":
    from p2_prep import SCEN, SEVS, SEEDS
elif DS in ("mhealth", "dsads", "wisdm", "ufro"):
    from mh_prep import SCEN, SEVS, SEEDS
else:
    from gen_scenarios import SCEN, SEVS, SEEDS

dev = "cuda"
P2 = SUB is not None  # PAMAP2 / MHEALTH layout (S-suffixed scenario files)
W = dict(np.load(os.path.join(ROOT, "data", SUB, "windows.npz") if P2 else os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
SD = os.path.join(ROOT, "data", SUB, "scen") if P2 else os.path.join(ROOT, "data", "scen")
RUNS = os.path.join(ROOT, RUNS_DIR)
RES = os.path.join(ROOT, RES_DIR)
NG = int(W["cow"].max()) + 1


def test_sets(fold, scen=None):
    sel = W["cow"] == fold
    clean = {k: v[sel] for k, v in W.items() if k not in ("cow", "end", "y")}
    yield "clean", 0.0, 0, clean
    for sc in (scen or SCEN):
        for sev in SEVS:
            for sd in SEEDS:
                z = np.load(os.path.join(SD, f"{sc}_{sev}_s{sd}_{'S' if P2 else 'C'}{fold}.npz"))
                yield sc, sev, sd, {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}


def nn_predict(net, X):
    out_p, out_u, out_r = [], [], []
    from model import MODS
    n = len(X[MODS[0]])
    with torch.no_grad():
        for s in range(0, n, 1024):
            B = {k: torch.from_numpy(np.ascontiguousarray(v[s:s + 1024])).to(dev) for k, v in X.items()}
            o = net(B)
            out_p.append((o["alpha"] / o["alpha"].sum(-1, keepdim=True)).cpu().numpy())
            out_u.append(o["u"].cpu().numpy()); out_r.append(o["r"].cpu().numpy())
    return np.concatenate(out_p), np.concatenate(out_u), np.concatenate(out_r)


def run(prefix, scen=None, out="scen"):
    rows, rel = [], {}
    if prefix == "gbm":
        import joblib
        models = {f: joblib.load(os.path.join(RUNS, "gbm", f"gbm_f{f}.joblib")) for f in range(NG)}
    else:
        from baselines import make
        runs = sorted(glob.glob(os.path.join(RUNS, prefix + "_f*_s*")))
        models = {}
        for r in runs:
            a = json.load(open(os.path.join(r, "summary.json")))
            net = make(a["variant"]).to(dev).eval()
            net.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location=dev), strict=False)
            models[(a["fold"], a["seed"])] = net
    for key, m in models.items():
        fold = key if prefix == "gbm" else key[0]
        mseed = 0 if prefix == "gbm" else key[1]
        y = W["y"][W["cow"] == fold]
        for sc, sev, sd, X in test_sets(fold, scen):
            if prefix == "gbm":
                p = m.predict_proba((gen_features(X) if DS in ("mhealth", "dsads", "wisdm", "ufro") else p2_features(X)) if P2 else window_features(X)); u = None; r = None
            else:
                p, u, r = nn_predict(m, X)
                rel.setdefault((sc, sev), []).append(r.mean(0))
            met = all_metrics(p, y, u)
            rows.append(dict(method=prefix, fold=fold, model_seed=mseed, scenario=sc, severity=sev, seed=sd,
                             macro_f1=met["macro_f1"], bacc=met["bacc"], ece=met["ece"], nll=met["nll"],
                             rc90=met["rc"][0.9], rc70=met["rc"][0.7], walk_f1=met["per_class"][0] if DS == "mmcows" else np.nan,
                             drink_f1=met["per_class"][5] if DS == "mmcows" else np.nan))
        print(prefix, key, "clean", round(rows[-76]["macro_f1"] if len(rows) >= 76 else rows[0]["macro_f1"], 4), flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, f"{out}_{prefix}.csv"), index=False)
    if rel:
        np.savez(os.path.join(RES, f"{out}rel_{prefix}.npz"),
                 keys=np.array([f"{k[0]}_{k[1]}" for k in rel]), vals=np.stack([np.mean(v, 0) for v in rel.values()]))
    s = df.groupby(["scenario", "severity"]).macro_f1.mean().unstack()
    print(s.round(3).to_string(), flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        if os.environ.get("ONLY_M6"):
            run(p, scen=["M6"], out="m6")
        else:
            run(p)




