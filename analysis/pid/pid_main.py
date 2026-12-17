"""PID synergy (BROJA) and conditional total correlation of the discretised single-modality GBM predictions vs our Syn.
Sources are discretised as the argmax class of each cached out-of-group single-modality HistGBM posterior (the same posteriors Syn uses);
the target is the activity label. Distributions are pooled over all held-out windows of the dataset.
  M = 2: PID(X1, X2; Y).
  M > 2: (a) mean over all modality pairs of the pairwise PID;  (b) PID with source 1 = best single modality (highest out-of-group F1) and
         source 2 = argmax of a GBM on all other modalities jointly (pid/oof_others.py).
  TC(X_1..X_M | Y) on the M discretised predictions: plug-in and Miller-Madow.
Outputs: pid/pid_kits.csv, pid/pid_pairs.csv, pid/pid_vs_syn.md"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, time, itertools
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import spearmanr
sys.path.insert(0, RELIA_ROOT + r"\pid"); sys.path.insert(0, RELIA_ROOT + r"\kits")
from pid_lib import broja, tc_given_y

DIR_PID = RELIA_ROOT + r"\pid"; RR = RELIA_ROOT + r"\IF_fusion\results_red"; A20 = RELIA_ROOT + r"\kits\arm20"
SUBS = {"mmcows": None, "pamap2": "p2", "mhealth": "mh", "dsads": "ds", "wisdm": "wi", "ufro": "uf"}
FULL = {"mmcows": "imu,head,baro,uwb,ntemp,ankle,cbt,thi", "pamap2": "hand,chest,ankle,hr,temp", "mhealth": "chest,ecg,ankle,arm",
        "dsads": "torso,rarm,larm,rleg,lleg", "wisdm": "pacc,pgyr,wacc,wgyr", "ufro": "bacc,bgyr,bori,macc,mgyr,mmag"}
_Y = {}


def labels(ds):
    if ds not in _Y:
        if ds.startswith("arm20"):
            T = pd.read_csv(os.path.join(A20, "raw", f"{'Arm20c' if ds == 'arm20c' else 'Arm20e'}_Acc_GNSS_features.csv")); y = T.label.values
        else:
            s = SUBS[ds]
            y = np.load(os.path.join(RELIA_ROOT + r"\IF_fusion\data", s, "windows.npz") if s else os.path.join(RELIA_ROOT + r"\IF_fusion\data\windows\labelled_s10.npz"))["y"]
        _Y[ds] = np.searchsorted(np.unique(y), y)
    return _Y[ds]


def disc(ds, mods):
    nm = f"oof_{ds}_{'-'.join(mods)}.npy"
    for d in ((A20,) if ds.startswith("arm20") else (RR, os.path.join(DIR_PID, "oof"))):
        if os.path.exists(os.path.join(d, nm)):
            return np.load(os.path.join(d, nm)).argmax(1)
    raise FileNotFoundError(nm)


def pid_task(args):
    ds, s1, s2 = args
    t0 = time.process_time()
    y = labels(ds); x1, x2 = disc(ds, s1), disc(ds, s2); K = int(max(y.max(), x1.max(), x2.max())) + 1
    P = np.bincount(np.ravel_multi_index((y, x1, x2), (K, K, K)), minlength=K ** 3).reshape(K, K, K).astype(float)
    d = broja(P, iters=1500)   # converged to 1e-5 bits by 1000 iterations on the largest problem (DSADS, K = 19)
    d.update(ds=ds, s1="-".join(s1), s2="-".join(s2), cpu_s=time.process_time() - t0, K=K)
    return d


if __name__ == "__main__":
    KITS = pd.read_csv(RELIA_ROOT + r"\kits\kits53_export.csv")
    OTH = pd.read_csv(os.path.join(DIR_PID, "oof_others_log.csv")).drop_duplicates(["ds", "kit"], keep="last")
    tasks = set()
    for _, k in KITS.iterrows():
        S = k.kit.split(",")
        for a, b in itertools.combinations(S, 2):
            tasks.add((k.ds, (a,), (b,)))
        if k.M > 2:
            o = OTH[(OTH.ds == k.ds) & (OTH.kit == k.kit)].iloc[0]
            tasks.add((k.ds, (o.best,), tuple(o.others.split("-"))))
    tasks = sorted(tasks)
    print(len(tasks), "PID problems", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NW", "12"))) as ex:
        res = list(ex.map(pid_task, tasks))
    PP = pd.DataFrame(res); PP.to_csv(os.path.join(DIR_PID, "pid_pairs.csv"), index=False)
    look = {(r.ds, r.s1, r.s2): r for r in PP.itertuples()}
    rows = []
    for _, k in KITS.iterrows():
        S = k.kit.split(","); t0 = time.process_time()
        pr = [look[(k.ds, a, b)] for a, b in itertools.combinations(S, 2)]
        rec = dict(ds=k.ds, kit=k.kit, M=k.M, cattle=k.ds in ("mmcows", "ufro", "arm20c", "arm20e"), farm=k.farm, syn_ours=k.syn, gap=k.gap,
                   tmc=k.tmc, equal=k.equal, pid_syn_pair=np.mean([p.syn for p in pr]), pid_red_pair=np.mean([p.red for p in pr]),
                   pid_I_pair=np.mean([p.I for p in pr]), pid_cpu_s=sum(p.cpu_s for p in pr))
        if k.M > 2:
            o = OTH[(OTH.ds == k.ds) & (OTH.kit == k.kit)].iloc[0]; p = look[(k.ds, o.best, o.others)]
            rec.update(pid_syn_bo=p.syn, pid_red_bo=p.red, pid_I_bo=p.I, best=o.best, bo_cpu_s=p.cpu_s, others_gbm_cpu_s=o.cpu_s)
            rec["pid_cpu_s"] += p.cpu_s
        else:
            rec.update(pid_syn_bo=rec["pid_syn_pair"], pid_red_bo=rec["pid_red_pair"], pid_I_bo=rec["pid_I_pair"], best="", bo_cpu_s=0, others_gbm_cpu_s=0)
        y = labels(k.ds); xs = [disc(k.ds, (m,)) for m in S]
        t1 = time.process_time()
        rec["tc_mm"] = tc_given_y(y, xs, mm=True); rec["tc_plugin"] = tc_given_y(y, xs, mm=False); rec["tc_cpu_s"] = time.process_time() - t1
        rows.append(rec)
    R = pd.DataFrame(rows)
    for t in ("pair", "bo"):
        R[f"pid_synmred_{t}"] = R[f"pid_syn_{t}"] - R[f"pid_red_{t}"]
    R.to_csv(os.path.join(DIR_PID, "pid_kits.csv"), index=False)
    print("done", len(R))
