"""MHEALTH (Banos et al. 2014) as a third benchmark: chest accelerometer, 2-lead ECG, ankle IMU and wrist IMU at 50 Hz.

Modalities: 'chest' (acc, 3 ch), 'ecg' (2 ch), 'ankle' (acc+gyro+mag, 9 ch), 'arm' (acc+gyro+mag, 9 ch).
10 subjects, 12 activities (label 0 = null is dropped), 5 s windows, 2.5 s stride, majority label >= 80%.

usage: DS=mhealth python mh_prep.py        -> data/mh/windows.npz, data/mh/norm.npz
       DS=mhealth python mh_prep.py scen   -> data/mh/scen/{sc}_{sev}_s{seed}_S{i}.npz  (M2, M4, M5, M6)
"""
import os, sys, zlib
import numpy as np, pandas as pd
from paths import ROOT

RAW = os.path.join(ROOT, "ext", "mhealth", "x", "MHEALTHDATASET")
OUT = os.path.join(ROOT, "data", "mh")
SUBJ = list(range(1, 11))
HFM = {"chest": [0, 1, 2], "ecg": [3, 4], "ankle": list(range(5, 14)), "arm": list(range(14, 23))}
FS, WIN, STRIDE = 50, 250, 125
SEVS, SEEDS, SCEN = [0.1, 0.3, 0.5, 0.7, 0.9], [0, 1, 2], ["M2", "M4", "M5", "M6"]


def load_subject(s):
    d = pd.read_csv(os.path.join(RAW, f"mHealth_subject{s}.log"), sep="\t", header=None).to_numpy(np.float64)
    return dict(act=d[:, 23].astype(int), x={m: d[:, c].astype(np.float32) for m, c in HFM.items()})


def compute_norm(S):
    return {f"{m}_mu": np.mean(np.concatenate([s["x"][m] for s in S]), 0) for m in HFM} | \
           {f"{m}_sd": np.std(np.concatenate([s["x"][m] for s in S]), 0) + 1e-6 for m in HFM}


def windows(s, nm):
    act = s["act"]
    ends, ys = [], []
    for e in range(WIN, len(act) + 1, STRIDE):
        v, c = np.unique(act[e - WIN:e], return_counts=True)
        lab = v[c.argmax()]
        if c.max() < 0.8 * WIN or lab == 0:
            continue
        ends.append(e); ys.append(lab - 1)
    ends = np.array(ends)
    out = {"y": np.array(ys), "end": ends}
    for m in HFM:
        x = (s["x"][m] - nm[m + "_mu"]) / nm[m + "_sd"]
        xw = np.stack([x[e - WIN:e] for e in ends])
        ok = np.isfinite(xw).all(-1)
        out[m] = np.nan_to_num(xw).astype(np.float32); out[m + "_m"] = ok.astype(np.float32)
    return out


def rng(*key):
    return np.random.default_rng(zlib.crc32("_".join(map(str, key)).encode()))


def corrupt(s, sc, sev, seed, si):
    """Stream-level corruption of one subject (same definitions as PAMAP2). 60 s segments for M5/M6."""
    s = {"act": s["act"], "x": {m: v.copy() for m, v in s["x"].items()}}
    r = rng("mh", sc, sev, seed, si)
    T = len(s["act"])
    if sc == "M2":  # bursts of about 0.25-40 s until a fraction sev of each stream is lost; ECG rides on the chest unit
        pool = np.array([25, 50, 100, 250, 500])
        for m in ["chest", "ankle", "arm"]:
            lost, tgt = 0, int(sev * T)
            mask = np.zeros(T, bool)
            while lost < tgt:
                L = int(r.choice(pool) * r.uniform(0.5, 4)); st = int(r.integers(0, T))
                new = ~mask[st:st + L]; mask[st:st + L] = True; lost += int(new.sum())
            s["x"][m][mask] = np.nan
            if m == "chest":
                s["x"]["ecg"][mask] = np.nan
    elif sc == "M4":
        k = {0.1: 2, 0.3: 5, 0.5: 10, 0.7: 20, 0.9: 50}[sev]
        drop = (np.arange(T) % k) != 0
        for m in HFM:
            s["x"][m][drop] = np.nan
    elif sc in ("M5", "M6"):
        seg = 60 * FS
        for a in range(0, T, seg):
            b = min(T, a + seg)
            for m in HFM:
                if r.random() >= sev:
                    continue
                if sc == "M5":
                    s["x"][m][a:b] = np.nan
                else:
                    x = s["x"][m][a:b].copy()
                    sd = np.nanstd(x, 0, keepdims=True); kind = r.integers(3); n = len(x)
                    if kind == 0: x[:] = x[int(r.integers(n))]
                    elif kind == 1: x += r.normal(0, 1, x.shape).astype(np.float32) * sd
                    else: x += (np.linspace(0, 2, n)[:, None] * sd * r.choice([-1, 1])).astype(np.float32)
                    s["x"][m][a:b] = x
    return s


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "scen"), exist_ok=True)
    S = [load_subject(s) for s in SUBJ]
    if len(sys.argv) > 1 and sys.argv[1] == "scen":
        nm = dict(np.load(os.path.join(OUT, "norm.npz")))
        for si, s in enumerate(S):
            for sc in SCEN:
                for sev in SEVS:
                    for sd in SEEDS:
                        f = os.path.join(OUT, "scen", f"{sc}_{sev}_s{sd}_S{si}.npz")
                        if os.path.exists(f):
                            continue
                        w = windows(corrupt(s, sc, sev, sd, si), nm)
                        np.savez(f, **{k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in w.items()})
            print("subject", si, "done", flush=True)
    else:
        nm = compute_norm(S)
        np.savez(os.path.join(OUT, "norm.npz"), **nm)
        allw = []
        for si, s in enumerate(S):
            w = windows(s, nm); w["cow"] = np.full(len(w["y"]), si)
            allw.append(w)
            print(SUBJ[si], len(w["y"]), np.bincount(w["y"], minlength=12), flush=True)
        W = {k: np.concatenate([w[k] for w in allw]) for k in allw[0]}
        np.savez(os.path.join(OUT, "windows.npz"), **W)
        print("windows", len(W["y"]), "classes", np.bincount(W["y"]))
