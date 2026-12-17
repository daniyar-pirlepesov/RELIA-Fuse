"""Task C2 report + assemble redundancy/syn_disjoint_pilot.md (C1 section from c1_section.md)."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, glob
import numpy as np, pandas as pd
DIR_REDUND = RELIA_ROOT + r"\redundancy"
K = pd.read_csv(RELIA_ROOT + r"\kits\kits53_export.csv")[["ds", "kit", "M", "syn", "gap"]]
D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(DIR_REDUND, "c2_pilot_*.csv")) if not f.endswith("_all.csv")]).merge(K, on=["ds", "kit"])
D["match"] = np.sign(D.syn_k) == np.sign(D.syn); D["right"] = (D.syn_k < 0) == (D.gap > 0)
D.to_csv(os.path.join(DIR_REDUND, "c2_pilot_all.csv"), index=False)
NA = {"mmcows": 10, "ufro": 10, "arm20c": 8, "arm20e": 6}
L = ["## C2: pilot size (Syn from only k labelled animals)\n",
     "For each cattle dataset, k animals are drawn at random (same draw for all kits of the dataset); the paper's HistGBM models are refitted "
     "leave-one-animal-out within those k animals only, and Syn_k = mean over the k held-out animals of F1(joint) - F1(product). "
     "Sign match = sign(Syn_k) = sign(full-herd Syn); sign rule right = Syn_k predicts the full-herd Dempster-minus-attention gap (UFRO 3 seeds). "
     "CPU time = process CPU seconds for all GBM fits of the kit (joint + its single-sensor models), 4-6 threads per job, i7-10700.\n",
     "Draws: " + ", ".join(f"{ds} {int(g.draw.nunique())} per k" for ds, g in D.groupby("ds")) + " (MmCows and UFRO cut from 20 to 5 draws to fit the time budget).\n",
     "| k | Kits | Sign match (mean over kits of the share of draws) | Expected sign-rule right (of 17; full herd: 16) | Kits with match >= 80% of draws | Median CPU s per kit [max] |",
     "|---|---|---|---|---|---|"]
for k, g in D.groupby("k"):
    pk = g.groupby(["ds", "kit"]).agg(match=("match", "mean"), right=("right", "mean"), cpu=("cpu_s", "median"))
    L.append(f"| {k} | {len(pk)} | {pk.match.mean():.2f} | {pk.right.sum():.1f} | {int((pk.match >= .8).sum())} | {g.cpu_s.median():.0f} [{g.cpu_s.max():.0f}] |")
full = (K[K.ds.isin(NA)].syn < 0) == (K[K.ds.isin(NA)].gap > 0)
L += ["", "### Per kit\n", "| Kit | M | Full-herd Syn | gap | k=3: Syn_k median, match | k=4 | k=5 |", "|---|---|---|---|---|---|---|"]
for (ds, kit), g in D.groupby(["ds", "kit"], sort=False):
    r = g.iloc[0]
    cells = [f"{g[g.k == k].syn_k.median():+.3f}, {g[g.k == k].match.mean():.2f}" if (g.k == k).any() else "--" for k in (3, 4, 5)]
    L.append(f"| {ds} {kit} | {r.M} | {r.syn:+.3f} | {r.gap:+.3f} | " + " | ".join(cells) + " |")
open(os.path.join(DIR_REDUND, "c2_section.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
hdr = ["# Task C: Syn on disjoint animals and from a small pilot herd\n",
       "Re-analysis only (no fusion retraining; GBM refits in C2). Scripts: c1_disjoint.py, c2_pilot.py, c2_report.py. "
       "CSVs: c1_per_unit.csv, c1_splits.csv, c2_pilot_<ds>.csv, c2_pilot_all.csv.\n"]
c1 = open(os.path.join(DIR_REDUND, "c1_section.md"), encoding="utf-8").read()
open(os.path.join(DIR_REDUND, "syn_disjoint_pilot.md"), "w", encoding="utf-8").write("\n".join(hdr) + "\n" + c1 + "\n\n" + "\n".join(L) + "\n")
print("\n".join(L))
