"""Run s1_infer.py for every one of the 51 kits in syn_ci.csv (TMC rule), cattle first."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import subprocess, sys, pandas as pd
FULL = {"mmcows": "imu,head,baro,uwb,ntemp,ankle,cbt,thi", "pamap2": "hand,chest,ankle,hr,temp", "mhealth": "chest,ecg,ankle,arm",
        "dsads": "torso,rarm,larm,rleg,lleg", "wisdm": "pacc,pgyr,wacc,wgyr", "ufro": "bacc,bgyr,bori,macc,mgyr,mmag"}
R = pd.read_csv(RELIA_ROOT + r"\IF_fusion\results_red\syn_ci.csv")
R["cat"] = R.ds.isin(["mmcows", "ufro"])
R = R.sort_values("cat", ascending=False, kind="stable")
variants = sys.argv[1].split(",") if len(sys.argv) > 1 else ["tmc"]
for _, r in R.iterrows():
    keep = "full" if r.kit == FULL[r.ds] else r.kit
    for v in variants:
        print("==", r.ds, r.kit, v, flush=True)
        subprocess.run([sys.executable, "-u", "s1_infer.py", r.ds, keep, v], cwd=RELIA_ROOT + r"\kits")
