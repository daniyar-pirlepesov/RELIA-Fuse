"""Fault detection on the M6 sets scored against the injected-fault ground truth.

Ground truth = the injected-fault flag from results/m6_fault_manifest.csv (written by gen_m6.py), not a change threshold.
Paired design: for every (model, cow, severity, seed) realisation and every stream that received a fault, the
positives are that stream's present windows in the M6 set and the negatives are the SAME windows in the clean set
(masks are identical by construction, so both labels are present in every group and prevalence is 0.5).
Scores: Dempster conflict, its causal 5-min mean, 1 - learned reliability, vacuity.

Also reported:
  * false alarms per monitored hour on clean test windows at the 1% validation threshold, and the detection rate
    of faulty windows at that threshold;
  * the 'magnitude' analysis of v1.0-submitted (label = mean |change| > 0.05 over padded entries, within the M6 set
    only), recomputed on the M6 sets, kept separately;
  * detect-then-drop macro-F1 on clean and M6.
usage: python detect_injected.py relia2_lf1.0 [equal_lf1.0 ...]   (checkpoints in runs/, or the folder in RUNS_SRC)
writes results/inj_{det,mag,dropfix,falsealarm}_<prefix>.csv
"""
import os, sys, glob, json
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from data import ROOT, SCEN_M6, COWS
from metrics import macro_f1
from model import MODS
import detect_drop as DD
import eval_scen as E
from baselines import make

dev = "cuda"
RUNS_SRC = os.environ.get("RUNS_SRC", os.path.join(ROOT, "runs"))
RES = os.path.join(ROOT, "results")
MAN = pd.read_csv(os.path.join(RES, "m6_fault_manifest.csv"))
SEVS, SEEDS = [0.1, 0.3, 0.5, 0.7, 0.9], [0, 1, 2]
REAL = {"stuck", "noise", "drift"}


def load_m6(f, sev, sd):
    z = np.load(os.path.join(SCEN_M6, f"M6_{sev}_s{sd}_C{f}.npz"))
    return {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}


def run(prefix):
    det, mag, fix, fa = [], [], [], []
    for rd in sorted(glob.glob(os.path.join(RUNS_SRC, prefix + "_f*_s*"))):
        a = json.load(open(os.path.join(rd, "summary.json")))
        net = make(a["variant"]).to(dev).eval()
        net.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=dev), strict=False)
        f, va = a["fold"], (a["fold"] + 1) % E.NG
        Xv = {k: v[E.W["cow"] == va] for k, v in E.W.items() if k not in ("cow", "end", "y")}
        _, sv, abv = DD.scores(net, Xv, E.W["end"][E.W["cow"] == va])
        thr = {k: np.array([np.quantile(v[~abv[:, i], i], 1 - DD.FAR) if (~abv[:, i]).sum() > 20 else np.inf
                            for i in range(len(MODS))]) for k, v in sv.items()}
        sel = E.W["cow"] == f
        y, end = E.W["y"][sel], E.W["end"][sel]
        Xc = {k: v[sel] for k, v in E.W.items() if k not in ("cow", "end", "y")}
        pc, sc_, abc = DD.scores(net, Xc, end)
        base = dict(method=prefix, fold=f, cow=COWS[f], model_seed=a["seed"])
        # clean: false alarms per monitored hour (10-s windows, stride 10 s)
        for k in sc_:
            for i, m in enumerate(MODS):
                pres = ~abc[:, i]
                fa.append(dict(**base, score=k, modality=m, present_windows=int(pres.sum()),
                               monitored_h=pres.sum() * 10 / 3600, alarms=int((sc_[k][pres, i] > thr[k][i]).sum())))
        row = dict(**base, scenario="clean", severity=0.0, seed=0, f1=macro_f1(y, pc.argmax(1)))
        for k in ("conflict", "conflict_s", "unrel"):
            flag = (sc_[k] > thr[k][None]) & ~abc
            p2_, _, _ = DD.scores(net, DD.masked(Xc, flag), end)
            row[f"f1_drop_{k}"] = macro_f1(y, p2_.argmax(1)); row[f"flag_rate_{k}"] = float(flag.mean())
        fix.append(row)
        for sev in SEVS:
            for sd in SEEDS:
                X = load_m6(f, sev, sd)
                p, s, ab = DD.scores(net, X, end)
                assert (ab == abc).all(), "absent pattern differs between clean and M6"
                row = dict(**base, scenario="M6", severity=sev, seed=sd, f1=macro_f1(y, p.argmax(1)))
                for k in ("conflict", "conflict_s", "unrel"):
                    flag = (s[k] > thr[k][None]) & ~ab
                    p2_, _, _ = DD.scores(net, DD.masked(X, flag), end)
                    row[f"f1_drop_{k}"] = macro_f1(y, p2_.argmax(1)); row[f"flag_rate_{k}"] = float(flag.mean())
                fix.append(row)
                man = MAN[(MAN.cow_idx == f) & np.isclose(MAN.severity, sev) & (MAN.seed == sd)].set_index("group")
                chg = DD.faulted(Xc, X)  # magnitude proxy of v1.0-submitted
                for i, m in enumerate(MODS):
                    ft = man.loc[m, "fault_type"]
                    pres = ~ab[:, i]
                    if ft in REAL and pres.sum() > 0:
                        changed = np.abs(X[m] - Xc[m]).reshape(len(y), -1).max(1)[pres] > 1e-3
                        for k in s:
                            yy = np.r_[np.ones(pres.sum()), np.zeros(pres.sum())]
                            vv = np.r_[s[k][pres, i], sc_[k][pres, i]]
                            det.append(dict(**base, severity=sev, seed=sd, score=k, modality=m, fault_type=ft,
                                            n_pos=int(pres.sum()), n_neg=int(pres.sum()), frac_changed=float(changed.mean()),
                                            auroc=roc_auc_score(yy, vv),
                                            det_rate=float((s[k][pres, i] > thr[k][i]).mean()),
                                            fa_rate_clean=float((sc_[k][pres, i] > thr[k][i]).mean())))
                    g = chg[:, i] & ~ab[:, i]
                    if 0 < g.sum() < len(g):
                        for k in s:
                            mag.append(dict(**base, severity=sev, seed=sd, score=k, modality=m, injected=ft,
                                            auroc=roc_auc_score(g, s[k][:, i]), prevalence=float(g.mean()), n=len(g)))
        print(prefix, f, a["seed"], flush=True)
    for nm, d in (("det", det), ("mag", mag), ("dropfix", fix), ("falsealarm", fa)):
        pd.DataFrame(d).to_csv(os.path.join(RES, f"inj_{nm}_{prefix}.csv"), index=False)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    for p in sys.argv[1:]:
        run(p)
