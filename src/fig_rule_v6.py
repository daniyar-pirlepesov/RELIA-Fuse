"""Fig. (v6): (a) Dempster minus attention vs synergy, 51 kits, cattle kits (two farms) with cluster-bootstrap 95% CIs;
(b) shortfall by strategy for cattle and human kits. Reads results_red/syn_ci.csv (seed-averaged gaps)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT

D = pd.read_csv(os.path.join(ROOT, "results_red", "syn_ci.csv"))
D["cattle"] = D.ds.isin(["mmcows", "ufro"])
COL = {"mmcows": ("#257de0", "o", "MmCows (barn, 6 kits)"), "ufro": ("#0b4f8a", "D", "UFRO-Collar (pasture, 9 kits)"),
       "pamap2": ("#f47230", "s", "PAMAP2"), "mhealth": ("#00b894", "^", "MHEALTH"), "dsads": ("#8e44ad", "P", "DSADS"),
       "wisdm": ("#c0392b", "v", "WISDM")}
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]
ax.axhline(0, color="#999999", lw=0.8); ax.axvline(0, color="#999999", lw=0.8, ls=":")
for ds, (c, mk, name) in COL.items():
    s = D[D.ds == ds]
    big = ds in ("mmcows", "ufro")
    if big:
        ax.errorbar(s.syn, s.gap, xerr=[s.syn - s.syn_lo, s.syn_hi - s.syn], yerr=[s.gap - s.gap_lo, s.gap_hi - s.gap],
                    fmt="none", ecolor=c, alpha=0.35, lw=0.7, zorder=2)
    ax.scatter(s.syn, s.gap, color=c, marker=mk, s=40 if big else 16, edgecolor="white", lw=0.6, zorder=4 if big else 3,
               alpha=1 if big else 0.45, label=name)
ax.set_xlabel("Synergy: joint F1 minus product-of-posteriors F1")
ax.set_ylabel("Dempster minus attention (macro-F1)")
ax.set_title("(a) 51 sensor kits; cattle kits with 95% CIs", fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6, loc="upper right")
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
ax = axs[1]
best = D[["tmc", "equal"]].max(axis=1)
D["s_tmc"] = best - D.tmc; D["s_eq"] = best - D.equal; D["s_syn"] = best - np.where(D.syn < 0, D.tmc, D.equal)
grp = {f"Cattle ({int(D.cattle.sum())})": D[D.cattle], f"Human ({int((~D.cattle).sum())})": D[~D.cattle]}
strat = [("s_tmc", "Always Dempster", "#257de0"), ("s_syn", "Synergy rule", "#555555"), ("s_eq", "Always attention", "#f47230")]
x = np.arange(len(grp)); w = 0.26
for i, (col, name, c) in enumerate(strat):
    v = [g[col].mean() for g in grp.values()]
    ax.bar(x + (i - 1) * w, v, w * 0.92, color=c, label=name)
    for xi, vi in zip(x, v):
        ax.text(xi + (i - 1) * w, vi + 0.001, f"{vi:.3f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(list(grp))
ax.set_ylabel("Mean shortfall vs better operator")
ax.set_title("(b) Choosing the rule", fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6.5, loc="upper center")
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
fig.tight_layout()
fd = os.path.join(ROOT, "latex_v6", "figures")
fig.savefig(os.path.join(fd, "fig_rule_v6.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(fd, "fig_rule_v6.png"), dpi=300, bbox_inches="tight")
print("ok")
