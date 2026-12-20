"""Generate the M6 (silent fault) test sets with the mask-preserving stuck fault, log the injected-fault manifest,
and check that every clean/corrupt pair has identical validity masks and token ages.

Writes  data/scen_m6/M6_{sev}_s{seed}_C{cow}.npz   (same layout as the other scenario files)
        results/m6_fault_manifest.csv              one row per (cow, severity, seed, stream group): the ground truth
                                                   used by detect_injected.py
        results/m6_mask_check.csv                  per file and stream: windows whose mask/age differs from clean
Optional: set M6_COMPARE_DIR to a folder of M6 files made by an earlier generator (e.g. the v1.0-submitted code)
to audit those files with the same check (read only).
Existing M6 files are reused only if data/scen_m6/FINGERPRINT.json matches the SHA-256 of this script, data.py and
gen_scenarios.py, of the clean windows, the normalisation statistics and the burst pool, and the severity/seed
lists. On a mismatch, or if files exist without a fingerprint, the script stops (FORCE_REBUILD=1 regenerates).
usage:  python gen_m6.py [workers]
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from data import (ROOT, CACHE, COWS, LABEL_DAY, MODS, WINDOWS, SCEN_M6, load_day, load_norm, DayView, stack,
                  Missingness, observed_burst_lengths)
from gen_scenarios import SEVS, SEEDS, feed_zone
from fingerprint import fingerprint, check, write

RES = os.path.join(ROOT, "results")
COMPARE = os.environ.get("M6_COMPARE_DIR", "")
CHECK = [m + "_m" for m in MODS] + [m + "_age" for m in ("uwb", "ntemp", "ankle", "cbt", "thi")]


def init():
    global _W, _st, _pool
    z = np.load(WINDOWS)
    _W = {k: z[k] for k in ["cow", "end"] + CHECK}
    _st = load_norm()
    _pool = np.load(os.path.join(CACHE, "burst_pool.npy"))


def compare(ci, X, tag, sev, seed):
    sel = _W["cow"] == ci
    rows = []
    for k in CHECK:
        a = _W[k][sel].astype(np.float32); b = np.asarray(X[k]).astype(np.float32)
        diff = np.abs(a - b).reshape(len(a), -1).max(1) > (1e-3 if k.endswith("_age") else 0.5)
        extra = dict(windows_gained=int(((b - a).reshape(len(a), -1).max(1) > 0.5).sum()),
                     windows_lost=int(((a - b).reshape(len(a), -1).max(1) > 0.5).sum())) if k.endswith("_m") else {}
        rows.append(dict(version=tag, cow=ci, severity=sev, seed=seed, key=k, n_windows=len(a),
                         windows_differ=int(diff.sum()), **extra))
    return rows


def job(args):
    sev, seed, ci, reuse = args
    t = time.time()
    f = os.path.join(SCEN_M6, f"M6_{sev}_s{seed}_C{ci}.npz")
    a = load_day(COWS[ci], LABEL_DAY, mmap=False)
    M = Missingness("M6", sev, seed, burst_pool=_pool, feed_zone=feed_zone)
    a = M.apply(a)
    man = [dict(cow=COWS[ci], cow_idx=ci, day=LABEL_DAY, scenario="M6", severity=sev, seed=seed, **r) for r in M.manifest]
    ends = _W["end"][_W["cow"] == ci]
    if not (reuse and os.path.exists(f)):   # reuse only files certified by a matching fingerprint
        dv = DayView(a, _st)
        w = stack([dv.window(int(e)) for e in ends])
        np.savez(f, **{k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in w.items()})
    z = np.load(f)
    chk = compare(ci, {k: z[k] for k in CHECK}, "current", sev, seed)
    if COMPARE:
        zo = np.load(os.path.join(COMPARE, f"M6_{sev}_s{seed}_C{ci}.npz"))
        chk += compare(ci, {k: zo[k] for k in CHECK}, "compare", sev, seed)
    return man, chk, round(time.time() - t, 1)


if __name__ == "__main__":
    os.makedirs(SCEN_M6, exist_ok=True); os.makedirs(RES, exist_ok=True)
    bp = os.path.join(CACHE, "burst_pool.npy")
    if not os.path.exists(bp):
        np.save(bp, observed_burst_lengths())
    import glob
    day_inputs = [p for c in COWS for p in sorted(glob.glob(os.path.join(CACHE, f"{c}_{LABEL_DAY}", "*.npy")))]
    day_inputs += sorted(glob.glob(os.path.join(CACHE, f"ref_{LABEL_DAY}", "*.npy")))
    fp = fingerprint(["gen_m6.py", "data.py", "gen_scenarios.py", "fingerprint.py"],
                     [WINDOWS, os.path.join(CACHE, "norm.npz"), bp] + day_inputs, sevs=SEVS, seeds=SEEDS, cows=COWS, day=LABEL_DAY)
    have = bool(glob.glob(os.path.join(SCEN_M6, "M6_*.npz")))
    fpath = os.path.join(SCEN_M6, "FINGERPRINT.json")
    reuse = check(fpath, fp, outputs_exist=have)
    print("reusing fingerprinted M6 files" if reuse else "generating all M6 files", flush=True)
    jobs = [(sev, seed, ci, reuse) for seed in SEEDS for sev in SEVS for ci in range(len(COWS))]
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    MAN, CHK = [], []
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        for i, (man, chk, dt) in enumerate(ex.map(job, jobs)):
            MAN += man; CHK += chk
            if i % 10 == 0:
                print(i, len(jobs), jobs[i], dt, "s", flush=True)
    man = pd.DataFrame(MAN); chk = pd.DataFrame(CHK)
    man.to_csv(os.path.join(RES, "m6_fault_manifest.csv"), index=False)
    chk.to_csv(os.path.join(RES, "m6_mask_check.csv"), index=False)
    m = chk[chk.key.str.endswith("_m")]
    for v in m.version.unique():
        mv = m[m.version == v]
        bad_files = mv.groupby(["severity", "seed", "cow"]).windows_differ.sum()
        print(f"{v}: files with any mask change {int((bad_files > 0).sum())}/{len(bad_files)}; "
              f"stream-windows changed {int(mv.windows_differ.sum())} (gained {int(mv.windows_gained.sum())}, lost {int(mv.windows_lost.sum())})")
    assert m[m.version == "current"].windows_differ.sum() == 0, "M6 changed a validity mask"
    a_ = chk[(chk.version == "current") & chk.key.str.endswith("_age")]
    assert a_.windows_differ.sum() == 0, "M6 changed a token age"
    print("ASSERT OK: every clean/M6 pair has identical masks and ages")
    if not reuse:
        write(fpath, fp)   # certify the complete, checked set
        print("wrote", fpath)
