"""Write kits/prior_corrected.md from prior_corrected_kits.csv."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon
R = pd.read_csv(RELIA_ROOT + r"\kits\prior_corrected_kits.csv")
U = pd.read_csv(RELIA_ROOT + r"\kits\prior_corrected_per_unit.csv")
L = ["# Prior-corrected Dempster / product rule (step 1)\n",
     "Inference only: per-modality Dirichlet opinions were recomputed from the saved TMC-rule checkpoints (re-inference reproduces the "
     "saved fused posterior to |dp| <= 4e-6 and the saved per-cow F1 exactly). Rules:\n",
     "* **DS**: reduced Dempster rule as in the paper (TMC rule).",
     "* **DS/pi**: DS divided by pi^(M-1), pi = class frequencies of the fold's training cows (no test labels).",
     "* **PROD/pi**: product of expected probabilities divided by pi^(M-1) (Bayes rule under conditional independence).",
     "* **PROD/q** (self-calibrated): product divided by q^(M-1), q = the heads' own average opinion on the fold's validation cow (no labels).",
     "",
     "Gaps are against Equal-Att; F1 is clean macro-F1 averaged over held-out cows (seed-averaged per cow first).\n",
     "## Cattle kits\n",
     "| Farm | Kit | M | Seeds | DS | DS/pi | PROD/pi | PROD/q | Equal-Att | DS/pi - DS: cows better/worse, Wilcoxon p | Gap DS | Gap DS/pi | Gap PROD/q | Syn | Sign rule DS / DS/pi / PROD/q |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
yn = lambda b: "yes" if b else "NO"
for r in R[R.cattle].itertuples():
    L.append(f"| {r.ds} | {r.kit} | {r.M} | {r.seeds} | {r.DS:.3f} | {r.DS_pc:.3f} | {r.PROD_pc:.3f} | {r.PROD_q:.3f} | {r.equal:.3f} | "
             f"{r.wins_pc}/{r.losses_pc}, {r.p_pc:.3f} | {r.gap_old:+.3f} | {r.gap_pc:+.3f} | {r.gap_PROD_q:+.3f} | {r.syn:+.3f} | "
             f"{yn(r.ok_old)} / {yn(r.ok_pc)} / {yn(r.ok_PROD_q)} |")
L += ["", "## Summary by domain\n",
      "| Kits | Rule | Mean F1 change vs DS | Kits better than DS | Cows better / worse | Mean NLL (DS: see first row) | Sign rule right | Spearman(Syn, gap) |",
      "|---|---|---|---|---|---|---|---|"]
for nm, S in (("cattle (15)", R[R.cattle]), ("human (36)", R[~R.cattle]), ("all (51)", R)):
    L.append(f"| {nm} | DS (paper) | 0 | -- | -- | {S.nll_DS.mean():.3f} | {int(S.ok_old.sum())} | {spearmanr(S.syn, S.gap_old)[0]:.2f} |")
    L.append(f"| {nm} | DS/pi | {S.d_pc.mean():+.3f} | {int((S.d_pc > 0).sum())} | {int(S.wins_pc.sum())}/{int(S.losses_pc.sum())} | {S.nll_DS_pc.mean():.3f} | "
             f"{int(S.ok_pc.sum())} | {spearmanr(S.syn, S.gap_pc)[0]:.2f} |")
    L.append(f"| {nm} | PROD/pi | {S.d_prodpc.mean():+.3f} | {int((S.d_prodpc > 0).sum())} | -- | {S.nll_PROD_pc.mean():.3f} | {int(S.ok_prodpc.sum())} | "
             f"{spearmanr(S.syn, S.gap_prodpc)[0]:.2f} |")
    for k, nmk in (("DS_q", "DS/q"), ("PROD_q", "PROD/q"), ("PROD_qm", "PROD/q_m x pi")):
        L.append(f"| {nm} | {nmk} | {S['d_' + k].mean():+.3f} | {int((S['d_' + k] > 0).sum())} | {int(S['wins_' + k].sum())}/{int(S['losses_' + k].sum())} | "
                 f"{S['nll_' + k].mean():.3f} | {int(S['ok_' + k].sum())} | {spearmanr(S.syn, S['gap_' + k])[0]:.2f} |")
c = R[R.cattle]
p_all = wilcoxon(c.d_PROD_q).pvalue
L += ["", f"Kit-level Wilcoxon (cattle, PROD/q - DS): p = {p_all:.3f}; (human): p = {wilcoxon(R[~R.cattle].d_PROD_q).pvalue:.3f}.", ""]
open(RELIA_ROOT + r"\kits\prior_corrected.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
