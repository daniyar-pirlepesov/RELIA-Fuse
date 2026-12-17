"""Rows of the v6 cattle sensor-kit table (15 kits, two farms) -> results_red/cattle15_rows.tex"""
import os
import numpy as np, pandas as pd
from data import ROOT

OD = os.path.join(ROOT, "results_red")
R = pd.read_csv(os.path.join(OD, "syn_ci.csv")); R = R[R.ds.isin(["mmcows", "ufro"])]
S = pd.read_csv(os.path.join(OD, "synergy.csv")).drop_duplicates(["ds", "kit"], keep="last"); S["ind"] = S.F_product - S.F_mean
R = R.merge(S[["ds", "kit", "ind"]], on=["ds", "kit"], how="left")
L = pd.concat([pd.read_csv(os.path.join(OD, "rule_test_cattle_r4.csv"))[["kit", "lavg"]].assign(ds="mmcows"),
               pd.read_csv(os.path.join(OD, "rule_test_ufro_full.csv"))[["kit", "lavg"]].assign(ds="ufro")])
R = R.merge(L, on=["ds", "kit"], how="left")
NM = {"imu,head,baro,uwb,ntemp,ankle,cbt,thi": "all eight streams", "imu,head,baro": "neck IMU, head direction, pressure",
      "imu,uwb,ankle": "neck IMU, UWB, ankle", "imu,ankle": "neck IMU, ankle", "uwb,ankle": "UWB, ankle", "imu,uwb": "neck IMU, UWB",
      "bacc,bgyr,bori,macc,mgyr,mmag": "all six streams", "bacc,bgyr": "BNO acc., BNO gyro", "macc,mgyr": "MPU acc., MPU gyro",
      "bacc,macc": "BNO acc., MPU acc.", "bgyr,mgyr": "BNO gyro, MPU gyro", "bacc,mmag": "BNO acc., MPU mag.",
      "bacc,bori": "BNO acc., BNO orientation", "macc,mgyr,mmag": "MPU acc., gyro, mag.", "bori,mmag": "BNO orientation, MPU mag."}


def n(x, d=3):
    s = f"{x:+.{d}f}" if abs(x) >= 0.0005 else f"{0:.{d}f}"
    return s.replace("-", "$-$")


rows = []
for ds, farm in (("mmcows", "MmCows"), ("ufro", "UFRO")):
    for _, r in R[R.ds == ds].iterrows():
        ok = (r.syn < 0) == (r.gap > 0)
        lav = "--" if pd.isna(r.lavg) else f"{r.lavg:.3f}"
        rows.append(f"{farm} {int(r['round'])} & {NM[r.kit]} & {n(r.syn)} [{n(r.syn_lo, 2)}, {n(r.syn_hi, 2)}] & {n(r.ind)} & "
                    f"{r.tmc:.3f} & {r.equal:.3f} & {n(r.gap)} [{n(r.gap_lo, 2)}, {n(r.gap_hi, 2)}] & {'\\checkmark' if ok else '$\\times$'} \\\\")
    if ds == "mmcows":
        rows.append("\\midrule")
open(os.path.join(OD, "cattle15_rows.tex"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
