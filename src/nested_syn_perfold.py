"""Nested synergy index with per-fold inputs (the generator of results/nested_syn_perfold.csv used in the paper).

For every outer test cow u (run nested_prep.py norm first):
  * inputs: the clean labelled windows are re-normalised with data/nested/norm_u{u}.npz (statistics of the other 9
    cows only) by the exact affine map nested_prep.renorm_key; if data/nested/win_u{u}/ exists, the result is checked
    against it (max_abs_err_vs_win_u);
  * features (gen_features, one block per stream) are computed from those per-fold windows, for the 9 non-outer
    cows only;
  * the class vocabulary is fixed to the 7 MmCows classes (CLASSES = [1..7] -> class indices 0..6), not taken from
    the labels present;
  * fitting and scoring use only the 9 non-outer cows: 3 animal groups (others[0::3], others[1::3], others[2::3]),
    out-of-group predictions of HistGradientBoosting (max_iter 200, learning rate 0.08, 31 leaves, random_state 0,
    balanced sample weights) for the joint feature vector and for each stream alone;
  * Syn = macro-F1(joint) - macro-F1(product of the 8 per-stream posteriors), macro-F1 averaged over the 9 cows;
    choice = Equal-Att if Syn > 0 else TMC.
Perturbation-invariance test (perturb): cow u's raw neck IMU (hf channels 0-5) and UWB (columns 1-7) are scaled by a
and shifted by b IN MEMORY (cache files untouched); global and per-fold statistics are recomputed from raw data, and
the 9 other cows' per-fold inputs, features and Syn are compared with the unperturbed path. Under per-fold
normalisation nothing of the 9 other cows may change beyond float32 round-off.
usage: python nested_syn_perfold.py syn [--outer 0,1,...] [--out nested_syn_perfold]
       python nested_syn_perfold.py perturb 0,5,9 [a b] [--out nested_syn_invariance]
Output files are never overwritten: choose a new --out name.
"""
import os, sys, time
import numpy as np, pandas as pd
import data as D
from data import ROOT, COWS, CLASSES, MODS, WINDOWS, load_norm, compute_norm, DayView, LABEL_DAY
from gen_feats import gen_features
from metrics import macro_f1
from nested_prep import renorm_key as _renorm_key

ND = os.path.join(ROOT, "data", "nested")
RES = os.path.join(ROOT, "results")
CL = np.arange(len(CLASSES))
KEYS = MODS + [m + "_m" for m in MODS]


def renorm_key(k, x, m, old, new):
    return _renorm_key(k, {k: x, k + "_m": m}, old, new)


def load_norm_u(u):
    z = np.load(os.path.join(ND, f"norm_u{u}.npz"))
    return {k: (z[f"{k}_m"], z[f"{k}_s"]) for k in ("imu", "head", "baro", "uwb", "ntemp", "minute")}


def perfold_inputs(G, sel, old, new):
    X = {}
    for m in MODS:
        X[m + "_m"] = G[m + "_m"][sel]
        X[m] = renorm_key(m, G[m][sel], X[m + "_m"], old, new)
    return X


def features(X):
    return {m: gen_features(X, [m]) for m in MODS}


def syn(feats, y, g, others):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    groups = [others[0::3], others[1::3], others[2::3]]

    def oof(X):
        P = np.zeros((len(y), len(CL)))
        for grp in groups:
            te = np.isin(g, grp); tr = ~te
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
            clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            p = np.full((te.sum(), len(CL)), 1e-6); p[:, np.searchsorted(CL, clf.classes_)] = clf.predict_proba(X[te]); P[te] = p
        return P
    Pj = oof(np.concatenate([feats[m] for m in MODS], 1))
    logprod = sum(np.log(np.clip(oof(feats[m]), 1e-6, 1)) for m in MODS)
    f1 = lambda P: float(np.mean([macro_f1(y[g == c], CL[P[g == c].argmax(1)]) for c in others]))
    Fj, Fp = f1(Pj), f1(logprod)
    return Fj, Fp, groups


def load_global():
    z = np.load(WINDOWS)
    return {k: z[k] for k in KEYS + ["y", "cow", "end"]}


def out_path(name):
    p = os.path.join(RES, name + ".csv")
    if os.path.exists(p):
        sys.exit(f"{p} exists; choose a new --out name")
    return p


def do_syn(outers, out_csv):
    G = load_global(); old = load_norm()
    rows = []
    for u in outers:
        t = time.time()
        others = [c for c in range(10) if c != u]
        sel = G["cow"] != u
        X = perfold_inputs(G, sel, old, load_norm_u(u))
        err = np.nan
        od = os.path.join(ND, f"win_u{u}")
        if os.path.isdir(od):
            assert (np.load(os.path.join(od, "cow.npy")) == G["cow"]).all()
            err = max(float(np.abs(np.asarray(np.load(os.path.join(od, m + ".npy"), mmap_mode="r")[sel]) - X[m]).max()) for m in MODS)
        y, g = G["y"][sel], G["cow"][sel]
        Fj, Fp, groups = syn(features(X), y, g, others)
        rows.append(dict(outer=u, outer_cow=COWS[u], cows_used="|".join(COWS[c] for c in others), groups=str(groups),
                         n_windows=int(sel.sum()), max_abs_err_vs_win_u=err, F_joint=Fj, F_product=Fp, syn=Fj - Fp,
                         syn_choice="equal" if Fj - Fp > 0 else "tmc", seconds=round(time.time() - t)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)


def perturb(us, a, b, out_csv, ref_csv=os.path.join(RES, "nested_syn_perfold.csv")):
    G = load_global(); old = load_norm()
    _orig = D.load_day
    rows = []
    for u in us:
        t = time.time(); cu = COWS[u]

        def patched(cow, day, mmap=True):
            x = _orig(cow, day, mmap=mmap)
            if cow == cu:
                x = dict(x)
                hf = np.array(x["hf"], dtype=np.float32, copy=True); hf[:, 0:6] = hf[:, 0:6] * a + b
                uw = np.array(x["uwb"], copy=True); uw[:, 1:8] = uw[:, 1:8] * a + b
                x.update(hf=hf, uwb=uw)
            return x
        D.load_day = patched
        try:
            others = [c for c in range(10) if c != u]
            Gp = compute_norm()
            Np = compute_norm(cows=[COWS[c] for c in others])
            Nu = load_norm_u(u)
            g_shift = max(float(np.abs(Gp[k][i] - old[k][i]).max()) for k in ("imu", "uwb") for i in (0, 1))
            nstat = max(float(np.abs(Np[k][i] - Nu[k][i]).max()) for k in Nu for i in (0, 1))
            sel = G["cow"] != u
            Xp, X0, d_glob = {}, {}, 0.0
            for m in MODS:
                mk = G[m + "_m"][sel]; gs = G[m][sel]
                gp = renorm_key(m, gs, mk, old, Gp)
                d_glob = max(d_glob, float(np.abs(gp - gs).max()))
                Xp[m] = renorm_key(m, gp, mk, Gp, Np); del gp
                X0[m] = renorm_key(m, gs, mk, old, Nu); del gs
                Xp[m + "_m"] = X0[m + "_m"] = mk
            d_in = max(float(np.abs(Xp[m] - X0[m]).max()) for m in MODS)
            c = others[0]; ix = np.flatnonzero(G["cow"] == c)[::200][:30]
            dv = DayView(patched(COWS[c], LABEL_DAY, mmap=False), Gp)
            rb = 0.0
            for i in ix:
                w = dv.window(int(G["end"][i]))
                for m in ("imu", "uwb"):
                    rb = max(rb, float(np.abs(renorm_key(m, np.asarray(w[m])[None], np.asarray(w[m + "_m"])[None], Gp, Np)[0]
                                              - X0[m][np.flatnonzero(sel).searchsorted(i)]).max()))
            iu = np.flatnonzero(G["cow"] == u)[::200][:30]
            dvu = DayView(patched(cu, LABEL_DAY, mmap=False), Np)
            own = max(float(np.abs(np.asarray(dvu.window(int(G["end"][i]))["imu"])
                                   - renorm_key("imu", G["imu"][i][None], G["imu_m"][i][None], old, Nu)[0]).max()) for i in iu)
            Fp_, F0 = features(Xp), features(X0)
            d_feat = max(float(np.nanmax(np.abs(Fp_[m] - F0[m]))) if np.isfinite(F0[m]).any() else 0.0 for m in MODS)
            nan_same = all(bool((np.isnan(Fp_[m]) == np.isnan(F0[m])).all()) for m in MODS)
            y, g = G["y"][sel], G["cow"][sel]
            Sj, Sp, _ = syn(Fp_, y, g, others)
            rsyn = np.nan
            if os.path.exists(ref_csv):
                r = pd.read_csv(ref_csv).set_index("outer")
                rsyn = float(r.loc[u, "syn"]) if u in r.index else np.nan
            rows.append(dict(outer=u, perturbation=f"cow {cu}: raw IMU and UWB x{a} + {b}", global_stat_shift=g_shift,
                             perfold_stat_maxdiff=nstat, global_path_input_maxdiff_9cows=d_glob, perfold_input_maxdiff_9cows=d_in,
                             raw_rebuild_maxdiff_9cows=rb, cow_u_own_input_change=own, feature_maxdiff_9cows=d_feat,
                             feature_nan_pattern_same=nan_same, syn_perturbed=Sj - Sp, syn_unperturbed=rsyn,
                             syn_absdiff=abs((Sj - Sp) - rsyn), seconds=round(time.time() - t)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        finally:
            D.load_day = _orig


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


if __name__ == "__main__":
    if sys.argv[1] == "syn":
        outers = [int(x) for x in opt("--outer", "0,1,2,3,4,5,6,7,8,9").split(",")]
        do_syn(outers, out_path(opt("--out", "nested_syn_perfold")))
    elif sys.argv[1] == "perturb":
        args = sys.argv[2:]
        if "--out" in args:
            i = args.index("--out"); args = args[:i] + args[i + 2:]
        pos = args
        a_, b_ = (float(pos[1]), float(pos[2])) if len(pos) > 2 else (1.7, 50.0)
        perturb([int(x) for x in pos[0].split(",")], a_, b_, out_path(opt("--out", "nested_syn_invariance")))
