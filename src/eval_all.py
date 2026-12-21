"""Evaluate every checkpoint of a method list on clean, M1-M5 (data/scen) and M6 (data/scen_m6, from gen_m6.py).

Differences from eval_scen.py:
  * each test set is loaded once per fold and scored by all models of that fold;
  * Gain@90 is computed twice: rc90 uses the class set of the full held-out y (a class whose windows are all
    rejected counts as F1 = 0), rc90_subset the class set of the kept subset (the v1.0-submitted rule);
  * coverage by class at 90% is reported;
  * per-window predictions (class, max prob, uncertainty) are saved, so any metric can be recomputed later;
  * a spec ending in @legacy builds the model with the baselines.py given by LEGACY_BASELINES (e.g. the file from
    the v1.0-submitted tag), so grid-baseline checkpoints trained with that code are evaluated exactly as trained.

usage: python eval_all.py <out_tag> <spec> [<spec> ...] [--folds 0-9] [--scen clean,M1,..,M6] [--resume]
  spec = name=prefix@rundir[@legacy]  e.g. relia3=relia3_lf1.0@../runs   grud=grud_lf1.0@../runs
writes results/<out_tag>_metrics.csv, results/<out_tag>_metrics.run.json (method list, scenarios, severities,
scenario seeds, source hashes) and results/preds/<out_tag>/<name>_f<fold>_s<seed>.npz

Output tags are never reused silently. If results/<out_tag>_metrics.csv exists, the script stops unless --resume is
given. With --resume the stored run record must match the current method specs, scenario list, severities, seeds and
source hashes; a fold is skipped only if its rows are exactly the expected key set
(method, fold, model seed, scenario, severity, scenario seed), with no missing, extra or duplicated key, and every
prediction file of the fold exists. A fold that fails the check is recomputed (its old rows are dropped).
Use a new out_tag whenever the method list, data version or scenario list changes.

Before anything is evaluated, the requested roster is checked: every method spec must have at least one checkpoint
in every requested fold and the same model seeds in every fold (otherwise the script stops). The run record also holds
the SHA-256 of every model.pt, and, for a scenario folder without FINGERPRINT.json, the name, size and modification
time of every scenario file the run reads, so --resume is refused after a model or a scenario file changes.
"""
import os, sys, glob, json, time, hashlib, importlib.util
import numpy as np, pandas as pd, torch
from data import ROOT, WINDOWS, SCEN, SCEN_M6
from metrics import macro_f1, ece, nll, risk_coverage, coverage_by_class
from sklearn.metrics import balanced_accuracy_score
from gen_scenarios import SEVS, SEEDS
import baselines as BL_NEW
from fingerprint import sha256_file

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
    specs, folds, scen, resume = [], list(range(10)), ["clean", "M1", "M2", "M3", "M4", "M5", "M6"], False
    it = iter(argv)
    for a in it:
        if a == "--folds":
            f0, f1 = map(int, next(it).split("-")); folds = list(range(f0, f1 + 1))
        elif a == "--scen":
            scen = next(it).split(",")
        elif a == "--resume":
            resume = True
        else:
            name, rest = a.split("=", 1)
            parts = rest.split("@")
            specs.append(dict(name=name, prefix=parts[0], rundir=parts[1], old=len(parts) > 2 and parts[2] == "legacy"))
    names = [s["name"] for s in specs]
    assert len(set(names)) == len(names), "method names must be unique"
    return specs, folds, scen, resume


KEY = ["method", "fold", "model_seed", "scenario", "severity", "seed"]


def checkpoints(sp, f):
    """(seed, run folder) of every checkpoint of spec sp on fold f."""
    out = []
    for r in sorted(glob.glob(os.path.join(sp["rundir"], sp["prefix"] + f"_f{f}_s*"))):
        out.append((json.load(open(os.path.join(r, "summary.json")))["seed"], r))
    return out


def expected_keys(specs, f, scen):
    keys = set()
    for sp in specs:
        for seed, _ in checkpoints(sp, f):
            for sc in scen:
                for sev, sd in ([(0.0, 0)] if sc == "clean" else [(sev, sd) for sev in SEVS for sd in SEEDS]):
                    keys.add((sp["name"], f, int(seed), sc, float(sev), int(sd)))
    return keys


def fold_complete(done, specs, f, scen, pdir):
    g = done[done.fold == f]
    have = [(r.method, int(r.fold), int(r.model_seed), r.scenario, float(r.severity), int(r.seed)) for r in g[KEY].itertuples(index=False)]
    exp = expected_keys(specs, f, scen)
    if not exp or len(have) != len(set(have)) or set(have) != exp:
        return False, f"{len(have)} rows ({len(have) - len(set(have))} duplicated), expected {len(exp)}; " \
                      f"missing {len(exp - set(have))}, unexpected {len(set(have) - exp)}"
    for sp in specs:
        for seed, _ in checkpoints(sp, f):
            if not os.path.exists(os.path.join(pdir, f"{sp['name']}_f{f}_s{seed}.npz")):
                return False, f"prediction file of {sp['name']} seed {seed} missing"
    return True, ""


def check_roster(specs, folds):
    """Stop unless every spec has checkpoints in every requested fold, with the same model seeds in each fold."""
    problems = []
    for sp in specs:
        seeds = {f: sorted(int(s) for s, _ in checkpoints(sp, f)) for f in folds}
        for f, values in seeds.items():
            if len(values) != len(set(values)):
                problems.append(f"{sp['name']}: duplicate seed on fold {f}: {values}")
        empty = [f for f in folds if not seeds[f]]
        if empty:
            problems.append(f"{sp['name']}: no checkpoint {sp['prefix']}_f<fold>_s* in {sp['rundir']} for folds {empty}")
        elif len({tuple(v) for v in seeds.values()}) > 1:
            problems.append(f"{sp['name']}: model seeds differ between folds {seeds}")
    if problems:
        sys.exit("requested roster incomplete:\n  " + "\n  ".join(problems))


def scenario_files(scen, folds):
    out = []
    for sc in scen:
        if sc == "clean":
            continue
        d = SCEN_M6 if sc == "M6" else SCEN
        out += [os.path.join(d, f"{sc}_{sev}_s{sd}_C{f}.npz") for f in folds for sev in SEVS for sd in SEEDS]
    return out


def run_record(specs, scen, folds):
    here = os.path.dirname(os.path.abspath(__file__))
    src = {}
    for fn in ("eval_all.py", "data.py", "metrics.py", "model.py", "baselines.py", "gen_scenarios.py"):
        src[fn] = hashlib.sha256(open(os.path.join(here, fn), "rb").read()).hexdigest()
    if any(s["old"] for s in specs):
        src["LEGACY_BASELINES"] = hashlib.sha256(open(os.environ["LEGACY_BASELINES"], "rb").read()).hexdigest()
    data = {"windows": sha256_file(WINDOWS)}
    for nm, d in (("scen_m6", SCEN_M6), ("scen", SCEN)):
        fpj = os.path.join(d, "FINGERPRINT.json")
        data[nm] = sha256_file(fpj) if os.path.exists(fpj) else "no fingerprint"
    for p in scenario_files(scen, folds):
        if data["scen_m6" if os.path.dirname(p) == SCEN_M6 else "scen"] == "no fingerprint":
            st = os.stat(p)
            data[os.path.basename(p)] = [st.st_size, st.st_mtime_ns]
    models = {}
    for sp in specs:
        for f in folds:
            for _, r in checkpoints(sp, f):
                models[sp["name"] + "/" + os.path.basename(r)] = sha256_file(os.path.join(r, "model.pt"))
    return dict(specs=[dict(s) for s in specs], scen=list(scen), sevs=[float(s) for s in SEVS], seeds=[int(s) for s in SEEDS],
                folds=list(folds), sources=src, data=data, models=models)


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
    specs, folds, scen, resume = parse(sys.argv[2:])
    tag = sys.argv[1]
    pdir = os.path.join(RES, "preds", tag)
    out_csv = os.path.join(RES, f"{tag}_metrics.csv"); rec_json = os.path.join(RES, f"{tag}_metrics.run.json")
    check_roster(specs, folds)
    rec = run_record(specs, scen, folds)
    done = None
    if os.path.exists(out_csv):
        if not resume:
            sys.exit(f"{out_csv} exists. Use a new output tag, or --resume to continue the same run.")
        old = json.load(open(rec_json)) if os.path.exists(rec_json) else None
        if old != json.loads(json.dumps(rec)):
            sys.exit(f"--resume refused: {rec_json} is missing or records a different method list, scenario list, "
                     "severities, seeds, data or source code. Use a new output tag.")
        done = pd.read_csv(out_csv)
    os.makedirs(pdir, exist_ok=True)
    json.dump(rec, open(rec_json, "w"), indent=1)
    W = dict(np.load(WINDOWS))
    rows = [] if done is None else done.to_dict("records")
    for f in folds:
        if done is not None:
            ok, why = fold_complete(done, specs, f, scen, pdir)
            if ok:
                print("fold", f, "complete (exact key set verified), skipped", flush=True); continue
            if (done.fold == f).any():
                print("fold", f, "incomplete:", why, "-> recomputing", flush=True)
                rows = [r for r in rows if r["fold"] != f]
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
