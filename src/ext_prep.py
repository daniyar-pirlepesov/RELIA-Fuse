"""Two further public benchmarks for the sensor-kit study (v4): DSADS and WISDM.

DSADS (Altun et al.; UCI 256): 8 subjects, 19 activities, 5 min each, five IMUs (torso, right arm, left arm, right leg,
  left leg; acc+gyro+mag = 9 ch) at 25 Hz, delivered as 5 s segments, which we join back into continuous streams.
  Windows: 5 s (the original segments), units = subjects (8).
WISDM 2019 (Weiss; UCI 507): 51 subjects, 18 activities, 3 min each, phone (trouser pocket) and watch (dominant
  wrist) accelerometer and gyroscope at 20 Hz. Phone and watch clocks are independent: streams are aligned only by the
  start of each activity recording and put on their own 20 Hz grid (nearest sample within 0.1 s, else missing).
  Windows: 10 s, no overlap; units = 10 groups of subjects (subject index mod 10).

usage: DS=dsads|wisdm python ext_prep.py        -> data/<sub>/windows.npz, norm.npz
       DS=dsads|wisdm python ext_prep.py scen   -> data/<sub>/scen/{sc}_{sev}_s{seed}_S{unit}.npz (M2, M4, M5, M6)
"""
import os, sys, zlib, glob
import numpy as np, pandas as pd
from data import ROOT
from model import DS, SUB, HF

SEVS, SEEDS, SCEN = [0.1, 0.3, 0.5, 0.7, 0.9], [0, 1, 2], ["M2", "M4", "M5", "M6"]
OUT = os.path.join(ROOT, "data", SUB)

if DS == "dsads":
    FS, WIN, STRIDE = 25, 125, 125
    RAW = os.path.join(ROOT, "ext", "dsads", "x", "data")
    UNITS = ["torso", "rarm", "larm", "rleg", "lleg"]

    def subjects():
        out = []
        for p in range(1, 9):
            xs, acts = [], []
            for a in range(1, 20):
                for s in range(1, 61):
                    d = np.loadtxt(os.path.join(RAW, f"a{a:02d}", f"p{p}", f"s{s:02d}.txt"), delimiter=",", dtype=np.float32)
                    xs.append(d); acts.append(np.full(len(d), a - 1))
            X = np.concatenate(xs)
            out.append(dict(act=np.concatenate(acts), x={u: X[:, 9 * i:9 * i + 9] for i, u in enumerate(UNITS)}))
            print("dsads subject", p, len(X), flush=True)
        return out, list(range(8))
elif DS == "ufro":
    # Second cattle dataset (Morales-Vargas et al. 2025, Frontiers Vet. Sci. 12:1630083; github.com/WASP-lab/db-cow-walking):
    # 10 Holstein cows on pasture, collar with BNO055 + MPU9250 IMUs at 10 Hz, 441 pre-cut labelled events
    # (walking, grazing, resting, miscellaneous). Each event is its own segment; units = cows (from the file name).
    FS, WIN, STRIDE = 10, 50, 25
    RAW = os.path.join(ROOT, "ext", "ufro", "x", "db-cow-walking-main")
    CLS = {"Walking": 0, "Grazing": 1, "Resting": 2, "Miscellaneous behaviors": 3}
    COLS = {"bacc": ["BNO055_ARX", "BNO055_ARY", "BNO055_ARZ", "BNO055_AX", "BNO055_AY", "BNO055_AZ"],
            "bgyr": ["BNO055_GX", "BNO055_GY", "BNO055_GZ"],
            "bori": ["BNO055_Q0", "BNO055_Q1", "BNO055_Q2", "BNO055_Q3", "BNO055_MX", "BNO055_MY", "BNO055_MZ"],
            "macc": ["MPU9250_AX", "MPU9250_AY", "MPU9250_AZ"], "mgyr": ["MPU9250_GX", "MPU9250_GY", "MPU9250_GZ"],
            "mmag": ["MPU9250_MX", "MPU9250_MY", "MPU9250_MZ"]}

    def subjects():
        out, cows = [], []
        for folder, c in CLS.items():
            for f in sorted(glob.glob(os.path.join(RAW, folder, "*.csv"))):
                cow = os.path.basename(f).split("_")[2]
                d = pd.read_csv(f)
                if len(d) < WIN:
                    continue
                x = {m: d[cs].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32) for m, cs in COLS.items()}
                out.append(dict(act=np.full(len(d), c), x=x)); cows.append(cow)
        ids = sorted(set(cows)); print("cows", ids, flush=True)
        return out, [ids.index(c) for c in cows]
else:
    FS, WIN, STRIDE = 20, 200, 200
    RAW = os.path.join(ROOT, "ext", "wisdm", "x", "inner", "wisdm-dataset", "raw")
    STREAMS = {"pacc": ("phone", "accel"), "pgyr": ("phone", "gyro"), "wacc": ("watch", "accel"), "wgyr": ("watch", "gyro")}
    LET = [c for c in "ABCDEFGHIJKLMOPQRS"]

    def read(dev, sen, sid):
        f = os.path.join(RAW, dev, sen, f"data_{sid}_{sen}_{dev}.txt")
        d = pd.read_csv(f, header=None, names=["s", "a", "t", "x", "y", "z"], dtype={"a": str}, on_bad_lines="skip")
        d["z"] = pd.to_numeric(d["z"].astype(str).str.rstrip(";"), errors="coerce")
        return d.dropna()

    def subjects():
        out, unit = [], []
        sids = sorted(int(os.path.basename(f).split("_")[1]) for f in glob.glob(os.path.join(RAW, "phone", "accel", "data_*")))
        for k, sid in enumerate(sids):
            D = {m: read(*STREAMS[m], sid) for m in STREAMS}
            xs, acts = {m: [] for m in STREAMS}, []
            for li, L in enumerate(LET):
                seg = {}
                for m, d in D.items():
                    e = d[d.a == L]
                    if len(e) < FS * 20:
                        continue
                    t = np.sort((e.t.to_numpy(np.float64) - e.t.min()) / 1e9)
                    e = e.iloc[np.argsort(e.t.to_numpy())]
                    seg[m] = (t, e[["x", "y", "z"]].to_numpy(np.float32))
                if not seg:
                    continue
                dur = min(180.0, min(v[0][-1] for v in seg.values()))
                g = np.arange(0, dur, 1 / FS)
                for m in STREAMS:
                    y = np.full((len(g), 3), np.nan, np.float32)
                    if m in seg:
                        t, v = seg[m]
                        i = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
                        j = np.where(np.abs(t[i - 1] - g) < np.abs(t[i] - g), i - 1, i)
                        ok = np.abs(t[j] - g) < 0.1
                        y[ok] = v[j[ok]]
                    xs[m].append(y)
                acts.append(np.full(len(g), li))
            out.append(dict(act=np.concatenate(acts), x={m: np.concatenate(v) for m, v in xs.items()}))
            unit.append(k % 10)
            print("wisdm subject", sid, len(out[-1]["act"]), flush=True)
        return out, unit


def compute_norm(S):
    return {f"{m}_mu": np.nanmean(np.concatenate([s["x"][m] for s in S]), 0) for m in HF} | \
           {f"{m}_sd": np.nanstd(np.concatenate([s["x"][m] for s in S]), 0) + 1e-6 for m in HF}


def windows(s, nm):
    act = s["act"]; ends, ys = [], []
    for e in range(WIN, len(act) + 1, STRIDE):
        v, c = np.unique(act[e - WIN:e], return_counts=True)
        if c.max() < 0.8 * WIN:
            continue
        ends.append(e); ys.append(v[c.argmax()])
    ends = np.array(ends); out = {"y": np.array(ys), "end": ends}
    for m in HF:
        x = (s["x"][m] - nm[m + "_mu"]) / nm[m + "_sd"]
        xw = np.stack([x[e - WIN:e] for e in ends])
        out[m] = np.nan_to_num(xw).astype(np.float32); out[m + "_m"] = np.isfinite(xw).all(-1).astype(np.float32)
    return out


def rng(*key):
    return np.random.default_rng(zlib.crc32("_".join(map(str, key)).encode()))


def corrupt(s, sc, sev, seed, si):
    """Same scenario definitions as PAMAP2/MHEALTH, with burst lengths and segments in seconds."""
    s = {"act": s["act"], "x": {m: v.copy() for m, v in s["x"].items()}}
    r = rng(DS, sc, sev, seed, si); T = len(s["act"])
    if sc == "M2":
        pool = np.array([0.5, 1, 2, 5, 10]) * FS
        for m in HF:
            lost, tgt = 0, int(sev * T); mask = np.zeros(T, bool)
            while lost < tgt:
                L = int(r.choice(pool) * r.uniform(0.5, 4)); st = int(r.integers(0, T))
                new = ~mask[st:st + L]; mask[st:st + L] = True; lost += int(new.sum())
            s["x"][m][mask] = np.nan
    elif sc == "M4":
        k = {0.1: 2, 0.3: 5, 0.5: 10, 0.7: 20, 0.9: 50}[sev]
        drop = (np.arange(T) % k) != 0
        for m in HF:
            s["x"][m][drop] = np.nan
    elif sc in ("M5", "M6"):
        seg = 60 * FS
        for a in range(0, T, seg):
            b = min(T, a + seg)
            for m in HF:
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


def cat(ws):
    return {k: np.concatenate([w[k] for w in ws]) for k in ws[0]}


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "scen"), exist_ok=True)
    S, unit = subjects()
    NU = max(unit) + 1
    if len(sys.argv) > 1 and sys.argv[1] == "scen":
        nm = dict(np.load(os.path.join(OUT, "norm.npz")))
        for u in range(NU):
            idx = [i for i in range(len(S)) if unit[i] == u]
            for sc in SCEN:
                for sev in SEVS:
                    for sd in SEEDS:
                        f = os.path.join(OUT, "scen", f"{sc}_{sev}_s{sd}_S{u}.npz")
                        if os.path.exists(f):
                            continue
                        w = cat([windows(corrupt(S[i], sc, sev, sd, i), nm) for i in idx])
                        np.savez(f, **{k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in w.items()})
            print("unit", u, "done", flush=True)
    else:
        nm = compute_norm(S); np.savez(os.path.join(OUT, "norm.npz"), **nm)
        allw = []
        for u in range(NU):
            for i in [i for i in range(len(S)) if unit[i] == u]:
                w = windows(S[i], nm); w["cow"] = np.full(len(w["y"]), u); allw.append(w)
        W = cat(allw)
        np.savez(os.path.join(OUT, "windows.npz"), **W)
        print("windows", len(W["y"]), "per unit", np.bincount(W["cow"]), "classes", np.bincount(W["y"]),
              "missing frac", {m: round(1 - float(W[m + "_m"].mean()), 3) for m in HF})
