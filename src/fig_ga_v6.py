"""Graphical abstract (v4): synergy test -> fusion rule choice, with the 39-kit scatter."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from data import ROOT

D = pd.read_csv(os.path.join(ROOT, "results_red", "syn_ci.csv"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig = plt.figure(figsize=(13.3, 5.3))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13.3); ax.set_ylim(0, 5.3); ax.axis("off")


def box(x, y, w, h, fc, ec, title, body):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="top", fontsize=11.5, weight="bold", color="#222222")
    ax.text(x + w / 2, y + h - 0.95, body, ha="center", va="top", fontsize=9.6, color="#333333", linespacing=1.45)


box(0.25, 1.0, 3.6, 3.9, "#f2f2f2", "#777777", "Barn sensors on dairy cows",
    "collar IMU, UWB position, ankle,\ntemperature: 10 Hz to 1 reading/min,\nmissing or silently faulty\n\nRELIA-Fuse: native-rate tokens,\nevidential opinion + reliability\nper sensor; beats grid Transformer,\nGRU-D, BRITS (0.06-0.08 F1 under\nsilent faults)")
box(4.35, 1.0, 3.9, 3.9, "#e3effc", "#257de0", "Which fusion rule?",
    "Dempster = Bayes rule for\nconditionally independent sensors\n\nSynergy test before training:\nSyn > 0: attention (barn kits\nwith collar/position + ankle)\nSyn < 0: Dempster (collar-only\nkits, most human kits)\n\nright rule on 13 of 15 cattle kits\nfrom two farms (12 pre-registered)")
for x0, x1 in [(3.9, 4.3), (8.35, 8.75)]:
    ax.annotate("", xy=(x1, 2.65), xytext=(x0, 2.65), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.3))
sub = fig.add_axes([0.725, 0.17, 0.265, 0.66])
D = D.rename(columns={"gap": "delta"})
COL = {"mmcows": ("#257de0", "o"), "ufro": ("#0b4f8a", "D"), "pamap2": ("#f47230", "s"), "mhealth": ("#00b894", "^"), "dsads": ("#8e44ad", "P"), "wisdm": ("#c0392b", "v")}
for ds, (c, m) in COL.items():
    s = D[D.ds == ds]; sub.scatter(s.syn, s.delta, color=c, marker=m, s=(60 if ds in ("mmcows", "ufro") else 18), alpha=(1 if ds in ("mmcows", "ufro") else 0.5), edgecolor="white", lw=0.5, label={"mmcows": "MmCows", "ufro": "UFRO-Collar"}.get(ds, ds.upper()))
sub.axhline(0, color="#999999", lw=0.8); sub.axvline(0, color="#999999", lw=0.8, ls=":")
sub.set_xlabel("Synergy index"); sub.set_ylabel("Dempster minus attention (F1)")
sub.set_title("51 kits (15 cattle, 36 human): Spearman $-0.65$", fontsize=10, loc="left")
for k in ("top", "right"): sub.spines[k].set_visible(False)
sub.legend(frameon=False, fontsize=7.5, loc="upper right")
out = os.path.join(ROOT, "latex_v6", "figures")
fig.savefig(os.path.join(out, "graphical_abstract.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(out, "graphical_abstract.png"), dpi=200, bbox_inches="tight")
print("ok")
