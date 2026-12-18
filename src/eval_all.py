"""Evaluate every checkpoint of a method list on clean, M1-M5 (data/scen) and M6 (data/scen_m6, from gen_m6.py).

Differences from eval_scen.py:
  * each test set is loaded once per fold and scored by all models of that fold;
  * Gain@90 is computed twice: rc90 uses the class set of the full held-out y (a class whose windows are all
    rejected counts as F1 = 0), rc90_subset the class set of the kept subset (the v1.0-submitted rule);
  * coverage by class at 90% is reported;
  * per-window predictions (class, max prob, uncertainty) are saved, so any metric can be recomputed later;
  * a spec ending in @legacy builds the model with the baselines.py given by LEGACY_BASELINES (e.g. the file from
    the v1.0-submitted tag), so grid-baseline checkpoints trained with that code are evaluated exactly as trained.

usage: python eval_all.py <out_tag> <spec> [<spec> ...] [--folds 0-9] [--scen clean,M1,..,M6]
  spec = name=prefix@rundir[@legacy]  e.g. relia3=relia3_lf1.0@../runs   grud=grud_lf1.0@../runs
writes results/<out_tag>_metrics.csv and results/preds/<out_tag>/<name>_f<fold>_s<seed>.npz
"""
import os, sys, glob, json, time, importlib.util
import numpy as np, pandas as pd, torch
from data import ROOT, WINDOWS, SCEN, SCEN_M6
from metrics import macro_f1, ece, nll, risk_coverage, coverage_by_class
from sklearn.metrics import balanced_accuracy_score
from gen_scenarios import SEVS, SEEDS
import baselines as BL_NEW

dev = "cuda"
RES = os.path.join(ROOT, "results")
_BL_OLD = None


def legacy_baselines():
    global _BL_OLD
    if _BL_OLD is None:
        path = os.environ.get("LEGACY_BASELINES")
        assert path, "set LEGACY_BASELINES to the baselines.py the @legacy checkpoints were trained with"
        spec = importlib.util.spec_from_file_location("baselines_legacy", path)
        _BL_OLD = importlib.util.module_from_spec(spec); spec.loader.exec_module(_BL_OLD)
    return _BL_OLD


def parse(argv):
    specs, folds, scen = [], list(range(10)), ["clean", "M1", "M2", "M3", "M4", "M5", "M6"]
    it = iter(argv)
    for a in it:
        if a == "--folds":
            f0, f1 = map(int, next(it).split("-")); folds = list(range(f0, f1 + 1))
        elif a == "--scen":
            scen = next(it).split(",")
        else:
            name, rest = a.split("=", 1)
            parts = rest.split("@")
            specs.append(dict(name=name, prefix=parts[0], rundir=parts[1], old=len(parts) > 2 and parts[2] == "legacy"))
    return specs, folds, scen


def test_sets(W, fold, scen):
    sel = W["cow"] == fold
    for sc in scen:
        if sc == "clean":
            yield sc, 0.0, 0, {k: v[sel] for k, v in W.items() if k not in ("cow", "end", "y")}
            continue
        for sev in SEVS:
            for sd in SEEDS:
                d = SCEN_M6 if sc == "M6" else SCEN
                z = np.load(os.path.join(d, f"{sc}_{sev}_s{sd}_C{fold}.npz"))
                yield sc, sev, sd, {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}


@torch.no_grad()
def predict(net, X):
    n = len(X["imu"]); P, U = [], []
    for s in range(0, n, 2048):
        B = {k: torch.from_numpy(np.ascontiguousarray(v[s:s + 2048])).to(dev) for k, v in X.items()}
        o = net(B)
        P.append((o["alpha"] / o["alpha"].sum(-1, keepdim=True)).float().cpu()); U.append(o["u"].float().cpu())
    return torch.cat(P).numpy(), torch.cat(U).numpy()


def main():
    specs, folds, scen = parse(sys.argv[2:])
    tag = sys.argv[1]
    W = dict(np.load(WINDOWS))
    pdir = os.path.join(RES, "preds", tag); os.makedirs(pdir, exist_ok=True)
    out_csv = os.path.join(RES, f"{tag}_metrics.csv")
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else None
    rows = [] if done is None else done.to_dict("records")
    for f in folds:
        if done is not None and (done.fold == f).any():
            print("fold", f, "already done", flush=True); continue
        t0 = time.time()
        models = []
        for sp in specs:
            for r in sorted(glob.glob(os.path.join(sp["rundir"], sp["prefix"] + f"_f{f}_s*"))):
                a = json.load(open(os.path.join(r, "summary.json")))
                BL = legacy_baselines() if sp["old"] else BL_NEW
                net = BL.make(a["variant"]).to(dev).eval()
                res = net.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location=dev), strict=False)
                if res.missing_keys or res.unexpected_keys:
                    print("WARNING key mismatch", r, res.missing_keys[:5], res.unexpected_keys[:5], flush=True)
                models.append((sp["name"], a["seed"], net, dict(pred=[], conf=[], u=[], key=[])))
        y = W["y"][W["cow"] == f]
        for sc, sev, sd, X in test_sets(W, f, scen):
            for name, seed, net, store in models:
                p, u = predict(net, X)
                pr = p.argmax(1)
                rc_new = risk_coverage(p, y, u, covs=(0.9, 0.7)); rc_old = risk_coverage(p, y, u, covs=(0.9, 0.7), fixed_labels=False)
                cbc = coverage_by_class(p, y, u, 0.9, K=p.shape[1])
                rows.append(dict(method=name, fold=f, model_seed=seed, scenario=sc, severity=sev, seed=sd,
                                 macro_f1=macro_f1(y, pr), bacc=float(balanced_accuracy_score(y, pr)), ece=ece(p, y), nll=nll(p, y),
                                 rc90_subset=rc_old[0.9], rc90=rc_new[0.9], rc70_subset=rc_old[0.7], rc70=rc_new[0.7],
                                 **{f"cov90_c{k}": cbc[k] for k in range(len(cbc))}))
                store["pred"].append(pr.astype(np.int8)); store["conf"].append(p.max(1).astype(np.float16))
                store["u"].append(u.astype(np.float16)); store["key"].append(f"{sc}_{sev}_{sd}")
        for name, seed, net, store in models:
            np.savez(os.path.join(pdir, f"{name}_f{f}_s{seed}.npz"), y=y, end=W["end"][W["cow"] == f], key=np.array(store["key"]),
                     pred=np.stack(store["pred"]), conf=np.stack(store["conf"]), u=np.stack(store["u"]))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print("fold", f, len(models), "models", round(time.time() - t0), "s", flush=True)
        del models; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
