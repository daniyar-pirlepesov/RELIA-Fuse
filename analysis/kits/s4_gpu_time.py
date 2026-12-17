"""Step 4(b): GPU wall time to train one operator on one kit over all folds, from the existing training logs
(last epoch line prints cumulative seconds since the start of training; excludes ~10-20 s process start-up per fold)."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, re, glob, json
import numpy as np, pandas as pd
LOGS = RELIA_ROOT + r"\IF_fusion\logs"
specs = [("MmCows", "full (8)", "{v}_lf1.0_f{f}_s0", range(10), "runs"),
         ("MmCows", "imu,uwb (2), 12 ep", "{v}_Kimu-uwb_lf1.0_f{f}_s0", range(10), "runs"),
         ("MmCows", "imu,head,baro (3), 20 ep", "{v}_Kimu-head-baro_lf1.0_f{f}_s0", range(10), "runs"),
         ("MmCows", "imu,uwb,ankle (3), 20 ep", "{v}_Kimu-uwb-ankle_lf1.0_f{f}_s0", range(10), "runs"),
         ("UFRO-Collar", "full (6)", "{v}_lf1.0_f{f}_s0", range(10), "runs_uf"),
         ("UFRO-Collar", "bacc,bgyr (2)", "{v}_Kbacc-bgyr_lf1.0_f{f}_s0", range(10), "runs_uf"),
         ("PAMAP2", "full (5)", "{v}_lf1.0_f{f}_s0", range(8), "runs_p2")]
rows = []
for farm, kit, pat, folds, rd in specs:
    for v in ("tmc", "equal", "lavg", "relia3", "concat", "grid_tf", "grud"):
        secs, ep = [], None
        for f in folds:
            name = pat.format(v=v, f=f)
            lg = os.path.join(LOGS, name + ".log")
            if not (os.path.exists(lg) and os.path.exists(os.path.join(RELIA_ROOT + r"\IF_fusion", rd, name, "summary.json"))):
                continue
            txt = open(lg, errors="ignore").read()
            m = re.findall(r"\{'ep': (\d+).*?'val_f1': ([0-9.e-]+)\}\s+(\d+)\s+s", txt)
            js = json.load(open(os.path.join(RELIA_ROOT + r"\IF_fusion", rd, name, "summary.json")))
            # logs/ is shared by all datasets: keep the log only if it belongs to this run (same final validation F1)
            if m and abs(float(m[-1][1]) - js["log"][-1]["val_f1"]) < 1e-9:
                secs.append(int(m[-1][2])); ep = int(m[-1][0]) + 1
        if len(secs) == len(folds):
            rows.append(dict(dataset=farm, kit=kit, operator=v, folds=len(folds), epochs=ep, gpu_minutes_all_folds=sum(secs) / 60,
                             sec_per_fold=np.mean(secs)))
R = pd.DataFrame(rows)
R.to_csv(RELIA_ROOT + r"\kits\cost_gpu_train.csv", index=False)
print(R.round(2).to_string())


