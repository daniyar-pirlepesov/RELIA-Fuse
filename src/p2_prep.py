"""PAMAP2 (Reiss & Stricker 2012) as a second, multi-rate benchmark.

Raw: 100 Hz rows; three wireless IMUs (hand, chest, ankle) with dropouts (NaN rows); heart rate
from a chest strap at ~9 Hz (NaN in between); skin temperature per IMU.
Here: IMUs (acc +-16 g, gyro, mag = 9 ch) decimated to 50 Hz -> 'hand','chest','ankle' (native-rate 10 Hz-like streams);
heart rate -> 'hr' low-rate tokens (latest beat-rate value per 1 s, 30 s history);
temperature -> 'temp' low-rate tokens (2 s means, 30 s history).
Subjects 101-108 (109 has almost no protocol data), 12 protocol activities, 5 s windows, 2.5 s stride.

usage: python p2_prep.py            -> data/p2/streams_S.npz, data/p2/windows.npz, data/p2/norm.npz
       python p2_prep.py scen       -> data/p2/scen/{sc}_{sev}_s{seed}_S{i}.npz  (M2, M4, M5, M6)
Existing scenario files are reused only if data/p2/scen/FINGERPRINT.json matches the SHA-256 of this script, the raw
recordings and norm.npz. On a mismatch, or if files exist without a fingerprint (e.g. made by an earlier release), the
script stops; move them away or set FORCE_REBUILD=1 to regenerate them.
"""
import os, sys, zlib
import numpy as np, pandas as pd
from paths import ROOT
from fingerprint import fingerprint, check, write

RAW = os.path.join(ROOT, "ext", "pamap2", "x", "PAMAP2_Dataset", "Protocol")
OUT = os.path.join(ROOT, "data", "p2")
SUBJ = [101, 102, 103, 104, 105, 106, 107, 108]
ACTS = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
NAMES = ["lying", "sitting", "standing", "walking", "running", "cycling", "nordic_walk", "asc_stairs", "desc_stairs",
         "vacuum", "ironing", "rope_jump"]
HFM = ["hand", "chest", "ankle"]
FS, WIN, STRIDE = 50, 250, 125
HR_K, HR_CTX, TP_K, TP_CTX = 30, 30.0, 15, 30.0
SEVS, SEEDS, SCEN = [0.1, 0.3, 0.5, 0.7, 0.9], [0, 1, 2], ["M2", "M4", "M5", "M6"]


def load_subject(s):
    d = pd.read_csv(os.path.join(RAW, f"subject{s}.dat"), sep=" ", header=None).to_numpy(np.float64)
    d = d[::2]  # 100 -> 50 Hz
    t = d[:, 0] - d[0, 0]
    act = d[:, 1].astype(int)
    hr = d[:, 2]
    hf, tp = [], []
    for o in (3, 20, 37):
        hf.append(np.concatenate([d[:, o + 1:o + 4], d[:, o + 7:o + 10], d[:, o + 10:o + 13]], 1))
        tp.append(d[:, o])
    return dict(t=t, act=act, hr=hr, hf=np.stack(hf, 1).astype(np.float32), temp=np.stack(tp, 1).astype(np.float32))


def compute_norm(S):
    hf = np.concatenate([s["hf"] for s in S])
    return dict(hf_mu=np.nanmean(hf, 0), hf_sd=np.nanstd(hf, 0) + 1e-6,
                hr_mu=np.nanmean(np.concatenate([s["hr"] for s in S])), hr_sd=np.nanstd(np.concatenate([s["hr"] for s in S])),
                tp_mu=np.nanmean(np.concatenate([s["temp"] for s in S]), 0), tp_sd=np.nanstd(np.concatenate([s["temp"] for s in S]), 0))


def windows(s, nm, labelled=True):
    """Token dicts for every window of one subject's (possibly corrupted) streams."""
    t, act = s["t"], s["act"]
    hf = (s["hf"] - nm["hf_mu"]) / nm["hf_sd"]
    hr = (s["hr"] - nm["hr_mu"]) / nm["hr_sd"]
    tp = (s["temp"] - nm["tp_mu"]) / nm["tp_sd"]
    hr_idx = np.where(np.isfinite(hr))[0]
    ends, ys = [], []
    for e in range(WIN, len(t) + 1, STRIDE):
        a = act[e - WIN:e]
        v, c = np.unique(a, return_counts=True)
        lab = v[c.argmax()]
        if c.max() < 0.8 * WIN or lab not in ACTS:
            continue
        ends.append(e); ys.append(ACTS.index(lab))
    ends = np.array(ends); N = len(ends)
    out = {"y": np.array(ys), "end": ends}
    for i, m in enumerate(HFM):
        x = np.stack([hf[e - WIN:e, i] for e in ends])
        ok = np.isfinite(x).all(-1)
        out[m] = np.nan_to_num(x).astype(np.float32); out[m + "_m"] = ok.astype(np.float32)
    # heart rate: latest value in each of the 30 one-second bins before the window end
    H, Ha, Hm = np.zeros((N, HR_K, 1), np.float32), np.zeros((N, HR_K), np.float32), np.zeros((N, HR_K), np.float32)
    P, Pa, Pm = np.zeros((N, TP_K, 3), np.float32), np.zeros((N, TP_K), np.float32), np.zeros((N, TP_K), np.float32)
    for n, e in enumerate(ends):
        te = t[e - 1]
        for k in range(HR_K):  # bins old -> new
            hi_t = te - (HR_K - 1 - k); lo_t = hi_t - 1
            j1 = np.searchsorted(t[hr_idx], hi_t, "right") - 1
            if j1 >= 0 and t[hr_idx[j1]] > lo_t:
                H[n, k, 0] = hr[hr_idx[j1]]; Ha[n, k] = (te - t[hr_idx[j1]]) / HR_CTX; Hm[n, k] = 1
            else:
                Ha[n, k] = (te - hi_t + 0.5) / HR_CTX
        for k in range(TP_K):
            hi = e - int((TP_K - 1 - k) * 2 * FS); lo = hi - 2 * FS
            if lo < 0:
                Pa[n, k] = 1.0; continue
            seg = tp[lo:hi]
            ok = np.isfinite(seg)
            if ok.any(0).all():
                P[n, k] = np.nanmean(seg, 0); Pm[n, k] = 1
            Pa[n, k] = (te - t[(lo + hi) // 2]) / TP_CTX
    out.update(hr=H, hr_age=Ha, hr_m=Hm, temp=P, temp_age=Pa, temp_m=Pm)
    return out


def rng(*key):
    return np.random.default_rng(zlib.crc32("_".join(map(str, key)).encode()))


def observed_bursts(S):
    L = []
    for s in S:
        for i in range(3):
            bad = ~np.isfinite(s["hf"][:, i]).all(-1)
            d = np.diff(np.r_[0, bad.astype(int), 0])
            L += list(np.where(d == -1)[0] - np.where(d == 1)[0])
    return np.array(L)


def corrupt(s, sc, sev, seed, si, bursts):
    """Stream-level corruption of one subject. 60 s segments for M5/M6."""
    s = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
    r = rng(sc, sev, seed, si)
    T = len(s["t"])
    if sc == "M2":  # bursts calibrated to the observed IMU dropout lengths (min 0.5 s), until a fraction sev is lost
        pool = bursts[bursts >= 25] if (bursts >= 25).sum() > 20 else np.array([25, 50, 100, 250, 500])
        for i in range(3):
            lost, tgt = 0, int(sev * T)
            mask = np.zeros(T, bool)
            while lost < tgt:
                L = int(r.choice(pool) * r.uniform(0.5, 4)); st = int(r.integers(0, T))
                new = ~mask[st:st + L]; mask[st:st + L] = True; lost += int(new.sum())
            s["hf"][mask, i] = np.nan; s["temp"][mask, i] = np.nan
            if i == 1:
                s["hr"][mask] = np.nan  # the HR strap rides on the chest unit
    elif sc == "M4":  # rate degradation
        k = {0.1: 2, 0.3: 5, 0.5: 10, 0.7: 20, 0.9: 50}[sev]
        drop = (np.arange(T) % k) != 0
        s["hf"][drop] = np.nan
        hi = np.where(np.isfinite(s["hr"]))[0]
        s["hr"][hi[(np.arange(len(hi)) % k) != 0]] = np.nan
    elif sc in ("M5", "M6"):
        seg = 60 * FS
        for a in range(0, T, seg):
            b = min(T, a + seg)
            for g in range(5):  # hand, chest, ankle, hr, temp
                if r.random() >= sev:
                    continue
                if sc == "M5":
                    if g < 3: s["hf"][a:b, g] = np.nan
                    elif g == 3: s["hr"][a:b] = np.nan
                    else: s["temp"][a:b] = np.nan
                else:
                    x = s["hf"][a:b, g] if g < 3 else (s["hr"][a:b, None] if g == 3 else s["temp"][a:b])
                    x = x.copy()
                    sd = np.nanstd(x, 0, keepdims=True); kind = r.integers(3); n = len(x)
                    if kind == 0:  # stuck: nearest fully observed row, written only into observed entries (masks unchanged)
                        i0 = int(r.integers(n)); fin = np.isfinite(x); ok = np.flatnonzero(fin.all(1))
                        if len(ok):
                            val = x[ok[np.argmin(np.abs(ok - i0))]].copy(); x[:] = np.where(fin, val[None, :], x)
                    elif kind == 1: x += r.normal(0, 1, x.shape) * sd
                    else: x += np.linspace(0, 2, n)[:, None] * sd * r.choice([-1, 1])
                    if g < 3: s["hf"][a:b, g] = x
                    elif g == 3: s["hr"][a:b] = x[:, 0]
                    else: s["temp"][a:b] = x
    return s


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "scen"), exist_ok=True)
    S = [load_subject(s) for s in SUBJ]
    if len(sys.argv) > 1 and sys.argv[1] == "scen":
        nm = dict(np.load(os.path.join(OUT, "norm.npz")))
        B = observed_bursts(S)
        fpath = os.path.join(OUT, "scen", "FINGERPRINT.json")
        fp = fingerprint(["p2_prep.py", "fingerprint.py"], [os.path.join(OUT, "norm.npz")] +
                         [os.path.join(RAW, f"subject{s}.dat") for s in SUBJ], scen=SCEN, sevs=SEVS, seeds=SEEDS)
        have = any(f.endswith(".npz") for f in os.listdir(os.path.join(OUT, "scen")))
        reuse = check(fpath, fp, outputs_exist=have)
        for si, s in enumerate(S):
            for sc in SCEN:
                for sev in SEVS:
                    for sd in SEEDS:
                        f = os.path.join(OUT, "scen", f"{sc}_{sev}_s{sd}_S{si}.npz")
                        if reuse and os.path.exists(f):
                            continue
                        w = windows(corrupt(s, sc, sev, sd, si, B), nm)
                        np.savez(f, **{k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in w.items()})
            print("subject", si, "done", flush=True)
        write(fpath, fp)
    else:
        nm = compute_norm(S)
        np.savez(os.path.join(OUT, "norm.npz"), **nm)
        allw = []
        for si, s in enumerate(S):
            w = windows(s, nm); w["cow"] = np.full(len(w["y"]), si)
            allw.append(w)
            print(SUBJ[si], len(w["y"]), np.bincount(w["y"], minlength=12),
                  {m: round(float(1 - w[m + "_m"].mean()), 4) for m in HFM + ["hr", "temp"]}, flush=True)
        W = {k: np.concatenate([w[k] for w in allw]) for k in allw[0]}
        np.savez(os.path.join(OUT, "windows.npz"), **W)
        b = observed_bursts(S)
        print("windows", len(W["y"]), "classes", np.bincount(W["y"]), "IMU dropout bursts: n", len(b),
              "median", np.median(b) / FS, "s, max", b.max() / FS, "s")
