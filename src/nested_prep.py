"""Nested (leakage-free) operator selection on MmCows, step 1 (CPU).

For every outer test cow u:
  * normalisation statistics are recomputed from the other 9 cows only (all interior days, unlabeled), and the
    clean labelled windows are re-normalised with them (exact affine map of the stored windows; checked against
    windows rebuilt from raw data) -> data/nested/win_u{u}/ (one .npy per field)
  * the GBM synergy index of the full 8-stream kit is computed on the 9 non-outer cows only, with 3 inner
    animal groups (out-of-group predictions) -> results/nested_syn.csv
  * the inner folds are written to results/nested_folds.csv (3 inner test cows per outer cow, validation = the
    next non-outer cow, training = the other 7).
Each data/nested/win_u{u}/ is reused only if data/nested/win_u{u}.fingerprint.json matches the SHA-256 of this
script, data.py, the clean windows, the global statistics and the raw cache files of the 9 cows used; otherwise the
script stops (FORCE_REBUILD=1 rebuilds). The fingerprint is written after the folder and its raw-rebuild check are
complete, so an interrupted run is never reused.
NOTE: `syn` below computes the synergy index from the GLOBAL-normalised windows with the class set of all 10 cows
(the analysis behind results/nested_syn.csv). The per-fold version used in the paper (per-fold inputs, fixed 7
classes, features from the 9 non-outer cows only) is nested_syn_perfold.py.
usage: python nested_prep.py [norm|syn|all]
"""
import os, sys, time, glob
import numpy as np, pandas as pd
from data import ROOT, COWS, LABEL_DAY, WINDOWS, CACHE, FULL_DAYS, compute_norm, load_norm, load_day, DayView, MODS
from fingerprint import fingerprint, check, write

ND = os.path.join(ROOT, "data", "nested"); os.makedirs(ND, exist_ok=True)
RES = os.path.join(ROOT, "results"); os.makedirs(RES, exist_ok=True)


def inner_folds(u):
    others = [c for c in range(10) if c != u]
    out = []
    for j in (0, 3, 6):
        t, v = others[j], others[(j + 1) % 9]
        tr = [c for c in others if c not in (t, v)]
        out.append(dict(outer=u, inner_test=t, inner_val=v, inner_train=",".join(map(str, tr))))
    return out


def renorm_key(k, sub, old, new):
    """Exact affine re-normalisation of one stored window field (DayView: (raw - mean) / sd, NaN -> 0)."""
    x = sub[k].astype(np.float32)
    if k == "baro_lvl":
        return (x * (old["baro"][1][0] / new["baro"][1][0])).astype(np.float32)
    sk, sl = {"ankle": ("minute", slice(0, 4)), "cbt": ("minute", slice(4, 5)), "thi": ("minute", slice(5, 6))}.get(k, (k, slice(None)))
    mo, so = old[sk][0][sl], old[sk][1][sl]; mn, sn = new[sk][0][sl], new[sk][1][sl]
    sel = (sub[k + "_m"][..., None] > 0) | (x != 0)
    y = x * (so / sn) if k == "baro" else (x * so + mo - mn) / sn   # baro: scaled, then centred per window
    return np.where(sel, y, x).astype(np.float32)

def do_norm():
    Z = np.load(WINDOWS)
    old = load_norm()
    W0 = {k: Z[k] for k in ("cow", "end")}
    chk = []
    for u in range(10):
        others = [COWS[c] for c in range(10) if c != u]
        raw = [p for c in others for d in FULL_DAYS for p in sorted(glob.glob(os.path.join(CACHE, f"{c}_{d}", "*.npy")))]
        raw += [p for d in FULL_DAYS for p in sorted(glob.glob(os.path.join(CACHE, f"ref_{d}", "*.npy")))]
        fp = fingerprint(["nested_prep.py", "data.py", "fingerprint.py"], [WINDOWS, os.path.join(CACHE, "norm.npz")] + raw,
                         outer=u, cows_used=others, days=FULL_DAYS)
        f = os.path.join(ND, f"win_u{u}.fingerprint.json")
        have = os.path.exists(os.path.join(ND, f"norm_u{u}.npz")) or os.path.exists(os.path.join(ND, f"win_u{u}"))
        if check(f, fp, outputs_exist=have):
            print("outer", u, "fingerprint matches, reused", flush=True)
            continue
        t = time.time()
        new = compute_norm(cows=others)
        np.savez(os.path.join(ND, f"norm_u{u}.npz"), **{f"{k}_m": v[0] for k, v in new.items()}, **{f"{k}_s": v[1] for k, v in new.items()},
                 cows_used=np.array(others))
        od = os.path.join(ND, f"win_u{u}"); os.makedirs(od, exist_ok=True)
        for k in Z.files:  # one key at a time (fits in 8 GB RAM)
            v = Z[k]
            if k in ("imu", "head", "baro", "uwb", "ntemp", "ankle", "cbt", "thi", "baro_lvl"):
                mk = {"baro_lvl": None}.get(k, k + "_m")
                sub = {k: v} if mk is None else {k: v, mk: Z[mk]}
                v = renorm_key(k, sub, old, new)
            np.save(os.path.join(od, k + ".npy"), v)
        W = {k: np.load(os.path.join(od, k + ".npy"), mmap_mode="r") for k in Z.files}
        # check: rebuild 50 windows of one training cow from raw data with the new statistics
        c = (u + 2) % 10
        ends = W0["end"][W0["cow"] == c][::150][:50]
        dv = DayView(load_day(COWS[c], LABEL_DAY, mmap=False), new)
        ix = np.flatnonzero(W0["cow"] == c)[::150][:50]
        err = 0.0
        for i, e in zip(ix, ends):
            w = dv.window(int(e))
            for k in ("imu", "head", "baro", "uwb", "ntemp", "ankle", "cbt", "thi", "baro_lvl"):
                err = max(err, float(np.abs(np.asarray(w[k]) - W[k][i]).max()))
        chk.append(dict(outer=u, cows_used="|".join(others), check_cow=COWS[c], max_abs_err=err, seconds=round(time.time() - t)))
        print(chk[-1], flush=True)
        write(f, fp)
    if chk:
        pd.DataFrame(chk).to_csv(os.path.join(RES, "nested_norm_check.csv"), mode="a", index=False,
                                 header=not os.path.exists(os.path.join(RES, "nested_norm_check.csv")))
    pd.DataFrame(sum([inner_folds(u) for u in range(10)], [])).to_csv(os.path.join(RES, "nested_folds.csv"), index=False)


def do_syn():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    from metrics import macro_f1
    from gen_feats import gen_features
    Z = np.load(WINDOWS); W = {k: Z[k] for k in Z.files}
    y, g = W["y"], W["cow"]; CL = np.unique(y)
    feats = {m: gen_features(W, [m]) for m in MODS}
    Xj = np.concatenate([feats[m] for m in MODS], 1)
    rows = []
    for u in range(10):
        t = time.time()
        others = [c for c in range(10) if c != u]
        groups = [others[0::3], others[1::3], others[2::3]]
        idx = np.flatnonzero(g != u)

        def oof(X):
            P = np.zeros((len(y), len(CL)))
            for grp in groups:
                te = np.isin(g, grp); tr = (g != u) & ~te
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
                clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
                p = np.full((te.sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(X[te]); P[te] = p
            return P
        Pj = oof(Xj)
        logprod = sum(np.log(np.clip(oof(feats[m]), 1e-6, 1)) for m in MODS)
        f1 = lambda P: float(np.mean([macro_f1(y[g == c], CL[P[g == c].argmax(1)]) for c in others]))
        Fj, Fp = f1(Pj), f1(logprod)
        rows.append(dict(outer=u, cows_used="|".join(COWS[c] for c in others), groups=str(groups), F_joint=Fj, F_product=Fp,
                         syn=Fj - Fp, syn_choice="equal" if Fj - Fp > 0 else "tmc", seconds=round(time.time() - t)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(RES, "nested_syn.csv"), index=False)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("norm", "all"):
        do_norm()
    if what in ("syn", "all"):
        do_syn()
