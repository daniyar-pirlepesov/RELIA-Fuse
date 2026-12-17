"""Stage 3: corrupted test windows for every scenario x severity x seed x cow (day-level protocol).

Same window end-times as the clean labelled set, so all methods are scored on identical windows.
Writes data/scen/{sc}_{sev}_s{seed}_C{cow}.npz (float16 to save space).
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from data import (ROOT, CACHE, COWS, LABEL_DAY, load_day, load_norm, DayView, stack, Missingness,
                  observed_burst_lengths)

OUTD = os.path.join(ROOT, "data", "scen")
SCEN = ["M1", "M2", "M3", "M4", "M5"] + (["M6"] if os.environ.get("WITH_M6") else [])
SEVS = [0.1, 0.3, 0.5, 0.7, 0.9]
SEEDS = [0, 1, 2]
_W = None


def init():
    global _W, _st, _pool
    _W = np.load(os.path.join(ROOT, "data", "windows", "labelled_s10.npz"))
    _W = dict(cow=_W["cow"], end=_W["end"])
    _st = load_norm()
    _pool = np.load(os.path.join(CACHE, "burst_pool.npy"))


def feed_zone(x, y):
    return y < -600  # cm; feed-bunk line at y ~ -710 cm (from UWB positions during feeding on 25 July)


def job(args):
    sc, sev, seed, ci = args
    f = os.path.join(OUTD, f"{sc}_{sev}_s{seed}_C{ci}.npz")
    if os.path.exists(f):
        return f
    a = load_day(COWS[ci], LABEL_DAY, mmap=False)
    a = Missingness(sc, sev, seed, burst_pool=_pool, feed_zone=feed_zone).apply(a)
    dv = DayView(a, _st)
    ends = _W["end"][_W["cow"] == ci]
    w = stack([dv.window(int(e)) for e in ends])
    np.savez(f, **{k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in w.items()})
    return f


if __name__ == "__main__":
    os.makedirs(OUTD, exist_ok=True)
    bp = os.path.join(CACHE, "burst_pool.npy")
    if not os.path.exists(bp):
        b = observed_burst_lengths()
        np.save(bp, b)
        print("observed IMU NaN bursts:", len(b), "median s", np.median(b), "p95", np.percentile(b, 95), "max", b.max(), flush=True)
    jobs = [(sc, sev, seed, ci) for seed in SEEDS for sc in SCEN for sev in SEVS for ci in range(10)]
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        for i, f in enumerate(ex.map(job, jobs)):
            if i % 25 == 0:
                print(i, len(jobs), os.path.basename(f), flush=True)
    print("done")

