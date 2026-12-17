"""Paper figures (PDF + PNG at 300 dpi) into IF_fusion/figures/."""
import os, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT
from model import MODS

FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
R = os.path.join(ROOT, "results_p2" if os.environ.get("DS") == "pamap2" else "results")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed categorical order (validated default palette), secondary encoding by marker
METHODS = [("relia3", "RELIA-Fuse", "#257de0", "o"),
           ("equal", "Equal-Att (native-rate)", "#f47230", "s"),
           ("concat", "Concat (native-rate)", "#00b894", "^"),
           ("tmc", "TMC (native-rate)", "#f2a600", "D"),
           ("grid_tf", "Grid Transformer", "#ee7fac", "v"),
           ("grud", "GRU-D (grid)", "#008a17", "P"),
           ("gbm", "Features + GBM", "#6a4ce2", "X"),
           ("noaug", "RELIA-Fuse v1, no corruption training", "#ec4647", "*")]
P2 = os.environ.get("DS") == "pamap2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def load(prefix_glob):
    fs = glob.glob(os.path.join(R, prefix_glob))
    d = pd.concat([pd.read_csv(f) for f in fs])
    d["method"] = d.method.str.replace("_lf1.0", "")
    return d.drop_duplicates(["method", "fold", "model_seed", "scenario", "severity", "seed"])


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2: robustness curves
df = load("scen_*.csv")
m6 = glob.glob(os.path.join(R, "m6_*.csv"))
if m6:
    d6 = load("m6_*.csv"); df = pd.concat([df, d6[d6.scenario == "M6"]])
clean = df[df.scenario == "clean"].groupby("method").macro_f1.mean()
titles = {"M1": "M1 animal-level kit loss", "M2": "M2 burst dropout", "M3": "M3 zone-dependent UWB",
          "M4": "M4 rate degradation", "M5": "M5 whole-modality removal", "M6": "M6 silent faults (unseen)"}
if P2:
    titles.update({"M2": "M2 burst dropout", "M4": "M4 rate degradation", "M5": "M5 modality removal (60 s)", "M6": "M6 silent faults (unseen)"})
scs = [s for s in ["M1", "M2", "M3", "M4", "M5", "M6"] if s in df.scenario.unique()]
fig, axs = plt.subplots(2, 3 if len(scs) > 4 else 2, figsize=(7.2 if len(scs) > 4 else 5.2, 4.6), sharey=True)
for ax, sc in zip(axs.flat, scs):
    for key, lab, col, mk in METHODS:
        s = df[(df.method == key) & (df.scenario == sc)]
        if s.empty or key not in clean:
            continue
        g = s.groupby("severity").macro_f1.mean()
        x = [0] + list(g.index); y = [clean[key]] + list(g.values)
        ax.plot(np.array(x) * 100, y, color=col, lw=2 if key == "relia3" else 1.4, marker=mk, ms=4,
                markeredgecolor="white", markeredgewidth=0.6, label=lab, zorder=3 if key == "relia3" else 2)
    ax.set_title(titles[sc], fontsize=8, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_xticks([0, 10, 30, 50, 70, 90])
    ax.set_ylim(0.05, 0.92 if P2 else 0.82)
for ax in axs[-1]:
    ax.set_xlabel("Severity (%)")
for ax in axs[:, 0]:
    ax.set_ylabel("Macro-F1 (LOSO, 8 subjects)" if P2 else "Macro-F1 (LOCO, 10 cows)")
for ax in list(axs.flat)[len(scs):]:
    ax.axis("off")
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "fig2_robustness_p2" if P2 else "fig2_robustness")
if P2:
    raise SystemExit

# ---------------------------------------------------------------- Fig 3: learned reliability
z = np.load(os.path.join(R, "rel_relia2_lf1.0.npz"))
rel = pd.DataFrame(z["vals"], index=z["keys"], columns=MODS)
rows = ["clean_0.0"] + [f"{s}_{v}" for s in ["M2", "M3", "M4"] for v in (0.1, 0.5, 0.9)]
rel = rel.loc[[r for r in rows if r in rel.index]]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
im = ax.imshow(rel.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f9ff", "#84b9f3", "#2370cd", "#0e3d7e"]),
               vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(MODS)), ["IMU", "Head", "Baro", "UWB", "Neck T", "Ankle", "CBT", "THI"], rotation=0)
ax.set_yticks(range(len(rel)), [r.replace("_", " @ ").replace("clean @ 0.0", "clean") for r in rel.index])
for i in range(rel.shape[0]):
    for j in range(rel.shape[1]):
        v = rel.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label("Mean reliability r")
ax.set_title("Learned reliability per modality (RELIA-Fuse-A)", fontsize=8, loc="left", color=INK)
save(fig, "fig3_reliability")

# ---------------------------------------------------------------- Fig 4: label efficiency
rows = []
for lf in ["0.1", "0.25", "1.0"]:
    for tag, lab in [("relia2", "No pre-training"), ("relia2_pt" if lf != "1.0" else "relia_pt", "With pre-training")]:
        for f in glob.glob(os.path.join(ROOT, "runs", f"{tag}_lf{lf}_f*_s0", "summary.json")):
            rows.append(dict(frac=float(lf), kind=lab, f1=json.load(open(f))["test_f1"]))
le = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for k, (lab, col, mk) in enumerate([("No pre-training", "#257de0", "o"), ("With pre-training", "#f47230", "s")]):
    g = le[le.kind == lab].groupby("frac").f1
    m, s = g.mean(), g.std() / np.sqrt(g.count())
    ax.errorbar(np.array(m.index) * 100 + (k - 0.5) * 2, m.values, yerr=1.96 * s.values, color=col, marker=mk, ms=4,
                lw=1.6, capsize=2, label=lab)
ax.set_xscale("log"); ax.set_xticks([10, 25, 100], ["10%", "25%", "100%"])
ax.set_xlabel("Labelled data used (share of 25 July)"); ax.set_ylabel("Macro-F1 (LOCO)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.legend(frameon=False)
save(fig, "fig4_label_efficiency")
print("figures written to", FIG)


