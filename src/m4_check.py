"""M4 thins high-rate streams with keep[::k], which uses no random numbers, so the three seed labels
give one identical pattern per cow and severity. This checks the stored M4 files. -> results/m4_seed_check.csv"""
import os
import numpy as np, pandas as pd
from data import ROOT, SCEN
rows = []
for sev in (0.1, 0.3, 0.5, 0.7, 0.9):
    for c in range(10):
        z = [np.load(os.path.join(SCEN, f"M4_{sev}_s{s}_C{c}.npz")) for s in (0, 1, 2)]
        same = all(np.array_equal(z[0][k], z[s][k]) for s in (1, 2) for k in z[0].files)
        rows.append(dict(severity=sev, cow=c, seeds_identical=same,
                         valid_imu_fraction=float(z[0]["imu_m"].astype(np.float32).mean())))
d = pd.DataFrame(rows); d.to_csv(os.path.join(ROOT, "results", "m4_seed_check.csv"), index=False)
print(d.groupby("severity").agg(identical=("seeds_identical", "mean"), valid_imu=("valid_imu_fraction", "mean")))
