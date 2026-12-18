"""Windowing, normalisation and the missingness protocol (M1-M5).

A sample is the window ending at second `end` of a cow-day. Each modality is
kept at its native rate as a short sequence of observation tokens with an age
(seconds before window end) and a validity mask; nothing is resampled or
imputed. Baselines that need a fixed grid build it from these tokens.

Modalities (8):
  imu      neck accel+mag, 10 Hz            last WIN_S seconds (WIN_S*10 samples)
  head     roll/pitch/yaw(sin,cos)/norm/rel, 10 Hz
  baro     differential pressure vs fixed reference tags, 10 Hz
  uwb      3D position + link quality, ~1/15 s   last UWB_K fixes within UWB_CTX s
  ntemp    neck device temperature, ~1/15 s      last 4 within 60 s
  ankle    lying + ankle accel, 1/60 s           last MIN_K minutes
  cbt      core body temperature, 1/60 s         last MIN_K minutes
  thi      barn THI, 1/60 s                      last MIN_K minutes
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "cache")
WINDOWS = os.path.join(ROOT, "data", "windows", "labelled_s10.npz")  # clean labelled windows (build_windows.py)
SCEN = os.path.join(ROOT, "data", "scen")         # corrupted test sets M1-M5 (gen_scenarios.py)
SCEN_M6 = os.path.join(ROOT, "data", "scen_m6")   # silent-fault test sets M6 with fault manifest (gen_m6.py)
META = json.load(open(os.path.join(CACHE, "meta.json")))
COWS, DAYS = META["cows"], META["days"]
LABEL_DAY = "0725"
FULL_DAYS = DAYS[1:-1]
CLASSES = [1, 2, 3, 4, 5, 6, 7]  # MmCows: walk, stand, feed-up, feed-down, lick, drink, lie
CLASS_NAMES = ["walking", "standing", "feeding_up", "feeding_down", "licking", "drinking", "lying"]
MODS = ["imu", "head", "baro", "uwb", "ntemp", "ankle", "cbt", "thi"]

WIN_S = 10          # high-rate window length (s)
UWB_K, UWB_CTX = 8, 120
NT_K, NT_CTX = 4, 60
MIN_K = 5

# --------------------------------------------------------------------------- loading


def load_day(cow, day, mmap=True):
    d = os.path.join(CACHE, f"{cow}_{day}")
    mm = "r" if mmap else None
    a = dict(hf=np.load(os.path.join(d, "hf.npy"), mmap_mode=mm),
             uwb=np.load(os.path.join(d, "uwb.npy")),
             ntemp=np.load(os.path.join(d, "ntemp.npy")),
             minute=np.load(os.path.join(d, "minute.npy")))
    rp = os.path.join(CACHE, f"ref_{day}", "ref_pressure.npy")
    a["ref_p"] = np.load(rp, mmap_mode=mm) if os.path.exists(rp) else None
    lp = os.path.join(d, "labels.npy")
    a["labels"] = np.load(lp) if os.path.exists(lp) else None
    a["cow"], a["day"] = cow, day
    return a


def hf_features(hf, ref_p):
    """Raw 12 hf channels -> model channels (imu 6, head 7, baro 1)."""
    imu = hf[:, 0:6]
    yaw = np.deg2rad(hf[:, 8:9])
    head = np.concatenate([hf[:, 6:8], np.sin(yaw), np.cos(yaw), hf[:, 9:11]], 1)
    p = hf[:, 11:12].astype(np.float64)
    if ref_p is not None:
        rp = ref_p[:, None].astype(np.float64)
        baro = np.where(np.isnan(rp), np.nan, p - rp)
    else:
        baro = p * np.nan
    return imu, head, baro.astype(np.float32)


# --------------------------------------------------------------------------- normalisation


def compute_norm(days=None, cows=None, step=50):
    """Unsupervised per-channel mean/std (labels not used)."""
    days = days or FULL_DAYS
    cows = cows or COWS
    acc = {k: [] for k in ("imu", "head", "baro", "uwb", "ntemp", "minute")}
    for c in cows:
        for d in days:
            a = load_day(c, d)
            imu, head, baro = hf_features(np.asarray(a["hf"][::step]), None if a["ref_p"] is None else np.asarray(a["ref_p"][::step]))
            acc["imu"].append(imu); acc["head"].append(head); acc["baro"].append(baro)
            acc["uwb"].append(a["uwb"][:, 1:8]); acc["ntemp"].append(a["ntemp"][:, 1:2]); acc["minute"].append(a["minute"])
    st = {}
    for k, v in acc.items():
        x = np.concatenate(v).astype(np.float64)
        st[k] = (np.nanmean(x, 0).astype(np.float32), (np.nanstd(x, 0) + 1e-6).astype(np.float32))
    # baro: per-window centring handles slow drift; keep global scale
    return st


def save_norm(st, path=os.path.join(CACHE, "norm.npz")):
    np.savez(path, **{f"{k}_m": v[0] for k, v in st.items()}, **{f"{k}_s": v[1] for k, v in st.items()})


def load_norm(path=os.path.join(CACHE, "norm.npz")):
    z = np.load(path)
    return {k: (z[f"{k}_m"], z[f"{k}_s"]) for k in ("imu", "head", "baro", "uwb", "ntemp", "minute")}


# --------------------------------------------------------------------------- labelled index


def label_index(stride=5, min_frac=0.5):
    """Windows on the label day: (cow_idx, end_sec, class_idx)."""
    rows = []
    for ci, c in enumerate(COWS):
        lab = load_day(c, LABEL_DAY)["labels"]
        for end in range(max(WIN_S, 60 * MIN_K), 86400 + 1, stride):
            seg = lab[end - WIN_S:end]
            seg = seg[seg > 0]
            if len(seg) < min_frac * WIN_S:
                continue
            v = np.bincount(seg, minlength=8)
            rows.append((ci, end, int(v.argmax()) - 1))
    return np.array(rows, np.int64)


# --------------------------------------------------------------------------- missingness protocol


def observed_burst_lengths():
    """Lengths (s) of real NaN runs in the 10 Hz IMU stream, used to calibrate M2."""
    out = []
    for c in COWS:
        for d in FULL_DAYS:
            m = np.isnan(np.asarray(load_day(c, d)["hf"][:, 0]))
            dm = np.diff(np.r_[0, m.astype(np.int8), 0])
            s, e = np.where(dm == 1)[0], np.where(dm == -1)[0]
            out.extend(((e - s) / 10.0).tolist())
    return np.array(out)


class Missingness:
    """Applies one scenario at one severity to a cow-day, deterministically per seed.

    scenario: none | M1 animal | M2 burst | M3 uwb_zone | M4 rate | M5 modality
    severity: 0..1
    Returns a modified copy of the cow-day arrays (raw values -> NaN / rows dropped).
    """
    RATE_LEVELS = {0.0: 1, 0.1: 2, 0.3: 5, 0.5: 10, 0.7: 20, 0.9: 50}  # keep every k-th 10 Hz sample

    def __init__(self, scenario, severity, seed, burst_pool=None, feed_zone=None):
        self.sc, self.p, self.seed = scenario, float(severity), seed
        self.burst_pool = burst_pool if burst_pool is not None else np.array([2.0, 10.0, 60.0, 600.0, 1800.0])
        self.feed_zone = feed_zone  # callable(x_cm, y_cm) -> bool

    def rng(self, cow, day, salt=0):
        import zlib
        h = zlib.crc32(repr((self.sc, round(self.p, 3), self.seed, cow, day, salt)).encode())
        return np.random.default_rng(h)

    def apply(self, a):
        if self.sc == "none" or self.p <= 0:
            return a
        a = dict(a)
        hf = np.array(a["hf"], copy=True)
        uwb, nt, mn = a["uwb"].copy(), a["ntemp"].copy(), a["minute"].copy()
        r = self.rng(a["cow"], a["day"])
        drop = set()
        if self.sc in ("M1", "M5"):
            # M1: the cheaper-kit modalities (ankle, cbt, ntemp, baro) absent per animal
            # M5: any modality absent; each removed with probability p (at least one kept)
            pool = ["ankle", "cbt", "ntemp", "baro"] if self.sc == "M1" else list(MODS)
            for m in pool:
                if r.random() < self.p:
                    drop.add(m)
            if len(drop) == len(MODS):
                drop.discard(MODS[r.integers(len(MODS))])
        if self.sc == "M2":
            self._bursts(hf, uwb, nt, mn, r)
            uwb, nt = self._u, self._n
        if self.sc == "M3":
            uwb = self._uwb_zone(uwb, r)
        if self.sc == "M6":  # silent faults: data keep arriving but are wrong (not seen in training)
            self._silent(hf, uwb, nt, mn, r)
        if self.sc == "M4":
            k = self.RATE_LEVELS[min(self.RATE_LEVELS, key=lambda s: abs(s - self.p))]
            keep = np.zeros(len(hf), bool)
            keep[::k] = True
            hf[~keep] = np.nan
        for m in drop:
            if m == "imu": hf[:, 0:6] = np.nan
            if m == "head": hf[:, 6:11] = np.nan
            if m == "baro": hf[:, 11] = np.nan
            if m == "uwb": uwb = uwb[:0]
            if m == "ntemp": nt = nt[:0]
            if m == "ankle": mn[:, 0:4] = np.nan
            if m == "cbt": mn[:, 4] = np.nan
            if m == "thi": mn[:, 5] = np.nan
        a.update(hf=hf, uwb=uwb, ntemp=nt, minute=mn)
        return a

    def _bursts(self, hf, uwb, nt, mn, r):
        """Each stream independently loses a fraction p of the day in bursts whose
        lengths are resampled from the pool of observed gaps (scaled x[1, 30])."""
        T = 86400.0

        def mask():
            m = np.zeros(int(T), bool)
            cov, target = 0, self.p * T
            while cov < target:
                # observed gap length x log-uniform factor in [1, 30], at least 10 s
                L = float(r.choice(self.burst_pool)) * float(np.exp(r.uniform(0, np.log(30))))
                L = int(min(max(L, 10), T * 0.5))
                s = int(r.integers(0, int(T) - L))
                cov += int((~m[s:s + L]).sum())
                m[s:s + L] = True
            return m
        for sl in (slice(0, 6), slice(6, 11), slice(11, 12)):
            m = np.repeat(mask(), 10)
            hf[m, sl] = np.nan
        mu = mask()
        self._u = uwb[~mu[np.clip(uwb[:, 0].astype(int), 0, 86399)]] if len(uwb) else uwb
        mt = mask()
        self._n = nt[~mt[np.clip(nt[:, 0].astype(int), 0, 86399)]] if len(nt) else nt
        for sl in (slice(0, 4), slice(4, 5)):
            m = mask()[::60]
            mn[m, sl] = np.nan

    FAULT_GROUPS = ["imu", "head", "baro", "uwb", "ntemp", "ankle", "cbt", "thi"]  # same order as MODS
    FAULT_KINDS = ["stuck", "noise", "drift"]

    def _silent(self, hf, uwb, nt, mn, r, a=None):
        """Each modality is faulty w.p. p; fault type uniform in {stuck, noise, drift}.
        stuck: frozen at one value all day; noise: + N(0, 1 sd); drift: bias ramping 0 -> 2 sd over the day.
        Applied in place to raw values; validity masks and timestamps are untouched, so the fault is silent.

        Stuck fault (corrected after v1.0-submitted): the earlier stuck branch copied a whole donor row, NaNs
        included, to every time point, which filled natural gaps (valid donor) or erased all observations
        (missing donor). Now the donor is the observed row (all affected channels finite) nearest to the randomly
        drawn row, and the stuck value is written only into entries that were observed, so every NaN stays NaN.
        The random-number stream is unchanged (no extra draws), so which streams are faulted, the fault types,
        the noise and the drift are identical to the v1.0-submitted M6 sets; only the stuck branch changes.
        Each decision is logged in self.manifest (one row per stream group): the injected-fault ground truth."""
        self.manifest = []

        def fault(x, name):
            rec = dict(group=name, faulted=1, fault_type="empty", donor_drawn=-1, donor_index=-1,
                       n_rows=int(len(x)), n_obs_entries=int(np.isfinite(x).sum()) if x.size else 0)
            if x.size == 0:
                return rec
            kind = int(r.integers(3))
            rec["fault_type"] = self.FAULT_KINDS[kind]
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sd = np.nanstd(x, 0, keepdims=True)
            n = len(x)
            if kind == 0:
                i0 = min(int(r.integers(n)), n - 1)
                rec["donor_drawn"] = i0
                fin = np.isfinite(x)
                ok = np.flatnonzero(fin.all(1))
                if len(ok) == 0:
                    rec["fault_type"] = "stuck_no_valid_donor"   # nothing observed: cannot receive the fault
                    return rec
                j = int(ok[np.argmin(np.abs(ok - i0))])
                rec["donor_index"] = j
                val = x[j].copy()
                x[:] = np.where(fin, val[None, :], x)
            elif kind == 1:
                x += r.normal(0, 1, x.shape).astype(x.dtype) * sd
            else:
                sgn = r.choice([-1, 1])
                rec["drift_sign"] = int(sgn)
                x += (np.linspace(0, 2, n)[:, None] * sd * sgn).astype(x.dtype)
            return rec
        groups = [(hf, slice(0, 6)), (hf, slice(6, 11)), (hf, slice(11, 12)), (uwb, slice(1, 4)), (nt, slice(1, 2)),
                  (mn, slice(0, 4)), (mn, slice(4, 5)), (mn, slice(5, 6))]
        for name, (arr, sl) in zip(self.FAULT_GROUPS, groups):
            if r.random() < self.p:
                sub = np.array(arr[:, sl], copy=True)
                self.manifest.append(fault(sub, name))
                arr[:, sl] = sub
            else:
                self.manifest.append(dict(group=name, faulted=0, fault_type="none", donor_drawn=-1, donor_index=-1,
                                          n_rows=int(len(arr)), n_obs_entries=-1))

    def _uwb_zone(self, uwb, r):
        """UWB fixes inside the feed zone are dropped with prob p, others with prob p/4;
        surviving in-zone fixes get extra position noise of up to 100 cm x p."""
        if not len(uwb):
            return uwb
        inz = self.feed_zone(uwb[:, 1], uwb[:, 2]) if self.feed_zone else np.zeros(len(uwb), bool)
        pd_ = np.where(inz, self.p, self.p / 4)
        keep = r.random(len(uwb)) >= pd_
        u = uwb[keep].copy()
        z = inz[keep]
        u[z, 1:4] += r.normal(0, 100 * self.p, (z.sum(), 3))
        return u


# --------------------------------------------------------------------------- window extraction


class DayView:
    """Normalised, model-ready arrays for one (possibly corrupted) cow-day."""

    def __init__(self, a, st):
        imu, head, baro = hf_features(np.asarray(a["hf"]), None if a["ref_p"] is None else np.asarray(a["ref_p"]))
        self.imu = ((imu - st["imu"][0]) / st["imu"][1]).astype(np.float32)
        self.head = ((head - st["head"][0]) / st["head"][1]).astype(np.float32)
        self.baro = (baro / st["baro"][1]).astype(np.float32)  # centred per window later
        u = a["uwb"]
        self.uwb_t = u[:, 0] if len(u) else np.zeros(0)
        self.uwb = ((u[:, 1:8] - st["uwb"][0]) / st["uwb"][1]).astype(np.float32) if len(u) else np.zeros((0, 7), np.float32)
        n = a["ntemp"]
        self.nt_t = n[:, 0] if len(n) else np.zeros(0)
        self.nt = ((n[:, 1:2] - st["ntemp"][0]) / st["ntemp"][1]).astype(np.float32) if len(n) else np.zeros((0, 1), np.float32)
        self.minute = ((a["minute"] - st["minute"][0]) / st["minute"][1]).astype(np.float32)
        self.labels = a["labels"]

    def window(self, end):
        """Dict of tokens for the window ending at second `end`."""
        s, e = (end - WIN_S) * 10, end * 10
        out = {}
        for k in ("imu", "head", "baro"):
            x = getattr(self, k)[s:e]
            m = ~np.isnan(x).any(1)
            x = np.nan_to_num(x)
            if k == "baro" and m.any():
                x = x - x[m].mean() * m[:, None]  # centre: remove slow drift, keep head-height motion
                # also expose the window mean level (height relative to ref) as a 2nd channel
            out[k], out[k + "_m"] = x, m.astype(np.float32)
        out["baro_lvl"] = np.float32(np.nanmean(getattr(self, "baro")[s:e]) if (~np.isnan(self.baro[s:e])).any() else 0.0)

        def tokens(t, v, K, ctx):
            i1 = np.searchsorted(t, end, side="right")
            i0 = np.searchsorted(t, end - ctx, side="left")
            i0 = max(i0, i1 - K)
            x = np.zeros((K, v.shape[1]), np.float32)
            age = np.zeros(K, np.float32)
            m = np.zeros(K, np.float32)
            n = i1 - i0
            if n > 0:
                x[K - n:] = np.nan_to_num(v[i0:i1])
                age[K - n:] = (end - t[i0:i1]) / ctx
                m[K - n:] = 1
            return x, age, m
        out["uwb"], out["uwb_age"], out["uwb_m"] = tokens(self.uwb_t, self.uwb, UWB_K, UWB_CTX)
        out["ntemp"], out["ntemp_age"], out["ntemp_m"] = tokens(self.nt_t, self.nt, NT_K, NT_CTX)
        mi = end // 60
        rows = self.minute[max(mi - MIN_K, 0):mi]
        rows = np.concatenate([np.full((MIN_K - len(rows), 6), np.nan, np.float32), rows]) if len(rows) < MIN_K else rows
        age = ((end - (np.arange(mi - MIN_K, mi) * 60 + 60)) / (60 * MIN_K)).astype(np.float32)
        for k, sl in (("ankle", slice(0, 4)), ("cbt", slice(4, 5)), ("thi", slice(5, 6))):
            x = rows[:, sl]
            m = (~np.isnan(x).any(1)).astype(np.float32)
            out[k], out[k + "_age"], out[k + "_m"] = np.nan_to_num(x), age, m
        return out


def stack(ws):
    return {k: np.stack([w[k] for w in ws]) for k in ws[0]}


def present(w):
    """Which modalities are observed in a window dict (for reliability analysis)."""
    return {m: float(np.asarray(w[m + "_m"]).mean()) for m in MODS}
