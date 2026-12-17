"""LaTeX rows for the supplementary sensor-kit tables (v4): 39 kits (Dempster vs attention) and 15 new kits (4 rules)."""
import os
import pandas as pd
from data import ROOT

R = os.path.join(ROOT, "results_red")
D = pd.read_csv(os.path.join(R, "rule_test_all.csv"))
V = pd.read_csv(os.path.join(R, "rule_test_v4.csv"))
NM = {"mmcows": "MmCows", "pamap2": "PAMAP2", "mhealth": "MHEALTH", "dsads": "DSADS", "wisdm": "WISDM"}
FULL = {"imu,head,baro,uwb,ntemp,ankle,cbt,thi": "all eight", "hand,chest,ankle,hr,temp": "all five", "chest,ecg,ankle,arm": "all four",
        "torso,rarm,larm,rleg,lleg": "all five", "pacc,pgyr,wacc,wgyr": "all four"}
KN = {"imu": "neck IMU", "head": "head", "baro": "pressure", "uwb": "UWB", "ankle": "ankle", "hr": "HR", "temp": "temp.",
      "ecg": "ECG", "hand": "hand", "chest": "chest", "arm": "arm", "torso": "torso", "rarm": "R arm", "larm": "L arm",
      "rleg": "R leg", "lleg": "L leg", "pacc": "phone acc.", "pgyr": "phone gyro", "wacc": "watch acc.", "wgyr": "watch gyro"}


def n(x):
    return ("$-$" if x < 0 else "+") + f"{abs(x):.3f}"


def kitname(k):
    return FULL[k] + r"$^\ast$" if k in FULL else ", ".join(KN[m] for m in k.split(","))


rows = []
D["round"] = D.new.map({False: "expl.", True: "P2"})
V["round"] = "P3"; V["delta"] = V.DA; V["wins"] = V.wDA
A = pd.concat([D[["ds", "kit", "syn", "tmc", "equal", "delta", "wins", "n", "round"]],
               V[["ds", "kit", "syn", "tmc", "equal", "delta", "wins", "n", "round"]]], ignore_index=True)
for _, r in A.iterrows():
    ok = r"\checkmark" if (r.syn < 0) == (r.delta > 0) else r"$\times$"
    rows.append(f"{NM[r.ds]} & {kitname(r.kit)} & {r['round']} & {n(r.syn)} & {r.tmc:.3f} & {r.equal:.3f} & {n(r.delta)} ({int(r.wins)}/{int(r.n)}) & {ok} \\\\")
open(os.path.join(R, "kits39_rows.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")
rows = []
for _, r in V.iterrows():
    rows.append(f"{NM[r.ds]} & {kitname(r.kit)} & {n(r.syn)} & {n(r.ind)} & {r.tmc:.3f} & {r.equal:.3f} & {r.concat:.3f} & {r.lavg:.3f} \\\\")
open(os.path.join(R, "kits15_rows.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")
print(len(A), len(V))
