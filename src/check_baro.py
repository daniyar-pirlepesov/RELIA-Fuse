"""Check that differential pressure (baro) is present for every cow-day after preprocessing.

Without data/cache/ref_<day>/ref_pressure.npy (written by preprocess_ref.py), data.hf_features sets the pressure
differential to NaN, so the pressure stream silently disappears from training, normalisation and all test sets.
Run from src/ after preprocess.py and preprocess_ref.py:  python check_baro.py
Exits with an error if any cow-day has no reference pressure or no finite pressure differential.
"""
import os, sys
import numpy as np
from data import CACHE, COWS, DAYS, load_day, hf_features

bad = []
for d in DAYS:
    if not os.path.exists(os.path.join(CACHE, f"ref_{d}", "ref_pressure.npy")):
        bad.append(f"day {d}: no ref_pressure.npy (run preprocess_ref.py)")
        continue
    for c in COWS:
        a = load_day(c, d)
        _, _, baro = hf_features(np.asarray(a["hf"][::50]), np.asarray(a["ref_p"][::50]))
        frac = float(np.isfinite(baro).mean())
        print(f"{c} {d}: finite pressure differential {frac:.3f}")
        if frac == 0:
            bad.append(f"{c} {d}: pressure differential is empty")
if bad:
    sys.exit("BARO CHECK FAILED\n" + "\n".join(bad))
print("BARO CHECK OK: every cow-day has a non-empty pressure differential")
