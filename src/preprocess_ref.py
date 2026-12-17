"""Reference barometer from the fixed tags T13/T14 (not on any cow).

Writes data/cache/ref_<day>/ref_pressure.npy (864000,) float32 = mean pressure of
T13 and T14 on the 10 Hz grid, used for differential barometry (cow neck height
relative to a fixed point, removing weather-driven pressure changes).
Also writes ref_uwb_noise.json: UWB position spread of the static tags (noise floor).
"""
import os, json
import numpy as np, pandas as pd
from preprocess import RAW, OUT, DAYS, day0, to_grid

noise = {}
for d in DAYS:
    t0 = day0(d)
    ps = []
    for tag in ("T13", "T14"):
        p = pd.read_csv(rf"{RAW}\main_data\pressure\{tag}\{tag}_{d}.csv")
        ps.append(to_grid(p.timestamp.to_numpy(), p[["pressure_Pa"]].to_numpy(np.float32), t0, 864000, 0.1)[:, 0])
        u = pd.read_csv(rf"{RAW}\main_data\uwb\{tag}\{tag}_{d}.csv").dropna()
        dev = np.hypot(u.coord_x_cm - u.coord_x_cm.median(), u.coord_y_cm - u.coord_y_cm.median())
        noise.setdefault(tag, {})[d] = dict(med_cm=float(dev.median()), p95_cm=float(dev.quantile(0.95)),
                                            z_sd_cm=float(u.coord_z_cm.std()))
    ref = np.nanmean(np.stack(ps), 0).astype(np.float32)
    od = os.path.join(OUT, f"ref_{d}")
    os.makedirs(od, exist_ok=True)
    np.save(os.path.join(od, "ref_pressure.npy"), ref)
    print(d, float(np.isnan(ref).mean()), float(np.nanstd(ps[0] - ps[1])), flush=True)
json.dump(noise, open(os.path.join(OUT, "ref_uwb_noise.json"), "w"), indent=1)
print("done")
