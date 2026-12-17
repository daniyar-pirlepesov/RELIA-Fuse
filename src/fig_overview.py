"""Figure 1 (method overview) and the graphical abstract, drawn with matplotlib."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from data import ROOT

FIG = os.path.join(ROOT, "figures")
INK, INK2 = "#191919", "#666666"
BLUE, BLUE_L, ORANGE_L, GRAY_L = "#257de0", "#e3effc", "#fde6d9", "#f2f2f2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})


def box(ax, x, y, w, h, text, fc=GRAY_L, ec=INK2, bold=False, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=0, shrinkB=0))


def overview(fname, w=11.0, h=4.6):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(-0.012, 1.012); ax.set_ylim(0, 1); ax.axis("off")
    streams = [("Neck IMU, head dir.,\npressure (10 Hz)", "conv stem"), ("UWB position,\nneck temp. (1/15 s)", "linear"),
               ("Ankle, core temp.,\nTHI (1/min)", "linear")]
    ys = [0.72, 0.46, 0.20]
    for (s, stem), y in zip(streams, ys):
        box(ax, 0.00, y, 0.14, 0.16, s)
        arrow(ax, 0.14, y + 0.08, 0.165, y + 0.08)
        box(ax, 0.165, y, 0.175, 0.16, f"tokens at native rate\n{stem} + \u03c6(age) + \u03c8(gap)\n\u2192 Transformer \u2192 z\u2098", fc=BLUE_L, ec=BLUE)
        arrow(ax, 0.34, y + 0.08, 0.365, y + 0.08)
        box(ax, 0.365, y, 0.105, 0.16, "evidential head\nDirichlet \u03b1\u2098, u\u2098", fc=BLUE_L, ec=BLUE)
        ax.plot([0.47, 0.49], [y + 0.08, y + 0.08], color=INK2, lw=0.9)
    ax.plot([0.49, 0.49], [0.20, 0.80], color=INK2, lw=0.9)
    box(ax, 0.165, 0.02, 0.305, 0.11, "training-time corruption M1\u2013M5 on token masks\n(silent faults M6 only at test time)", fc=ORANGE_L, ec="#f47230", fs=7)
    box(ax, 0.51, 0.74, 0.14, 0.22, "reliability r\u2098 from u\u2098,\ndensity, staleness,\ncontext\n(r\u2098 = 0 if absent)", fc="#ffffff", ec=INK2)
    box(ax, 0.51, 0.42, 0.14, 0.24, "(a) reliability-gated\nattention\nscore + \u03b2 log r\u2c7c\n\u2192 opinion \u03b1_A", fc=BLUE_L, ec=BLUE)
    box(ax, 0.51, 0.08, 0.14, 0.26, "(b) Shafer discounting\nb\u0303\u2098 = r\u2098 b\u2098\n\u0169\u2098 = 1 \u2212 r\u2098(1 \u2212 u\u2098)", fc=BLUE_L, ec=BLUE)
    arrow(ax, 0.49, 0.85, 0.51, 0.85); arrow(ax, 0.49, 0.54, 0.51, 0.54); arrow(ax, 0.49, 0.21, 0.51, 0.21)
    ax.plot([0.49, 0.49], [0.80, 0.85], color=INK2, lw=0.9)
    arrow(ax, 0.58, 0.74, 0.58, 0.66)
    ax.plot([0.65, 0.665, 0.665], [0.85, 0.85, 0.30], color=INK2, lw=0.9); arrow(ax, 0.665, 0.30, 0.65, 0.30)
    box(ax, 0.70, 0.30, 0.11, 0.26, "Dempster\ncombination\n(reduced rule)", fc="#ffffff", ec=INK, bold=True)
    arrow(ax, 0.65, 0.54, 0.70, 0.48); arrow(ax, 0.65, 0.18, 0.70, 0.36)
    box(ax, 0.85, 0.30, 0.15, 0.26, "fused Dirichlet \u03b1_F\n\u2192 class and\nuncertainty u_F", fc="#ffffff", ec=INK)
    arrow(ax, 0.81, 0.43, 0.85, 0.43)
    box(ax, 0.70, 0.72, 0.30, 0.22, "label-free fault score: Dempster conflict\nof modality m against the others\n\u2192 optional detect-then-drop", fc=GRAY_L, ec=INK2, fs=7)
    fig.savefig(os.path.join(FIG, fname + ".pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, fname + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

overview("fig1_overview")

# graphical abstract: 1328 x 531 px minimum (w x h); drawn at 13.28 x 5.31 in, 200 dpi
fig = plt.figure(figsize=(13.28, 5.31))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.005, 1.005); ax.set_ylim(0, 1); ax.axis("off")
plt.rcParams.update({"font.size": 13})
box(ax, 0.005, 0.56, 0.22, 0.36, "Asynchronous wearables\n10 Hz → 1 reading/min\nmissing, degraded or\nsilently faulty", fs=15)
box(ax, 0.005, 0.08, 0.22, 0.40, "Six-scenario benchmark\nM1 kit loss, M2 bursts,\nM3 zone loss, M4 rate,\nM5 removal,\nM6 silent faults (unseen)", fc=ORANGE_L, ec="#f47230", fs=14)
arrow(ax, 0.227, 0.74, 0.27, 0.66); arrow(ax, 0.227, 0.28, 0.27, 0.36)
box(ax, 0.27, 0.08, 0.30, 0.84, "RELIA-Fuse\n\nnative-rate tokens, no resampling\nevidential opinion per modality\nlearned reliability rₘ\nattention + Shafer discounting\n→ Dempster combination", fc=BLUE_L, ec=BLUE, fs=15)
arrow(ax, 0.57, 0.50, 0.61, 0.50)
ax.add_patch(FancyBboxPatch((0.61, 0.08), 0.385, 0.84, boxstyle="round,pad=0.01,rounding_size=0.015", fc="#ffffff", ec=INK, lw=0.8))
ax.text(0.625, 0.86, "Findings: dairy cows (MmCows), people (PAMAP2)", fontsize=14, fontweight="bold", color=INK, va="top")
ax.text(0.625, 0.76,
        "• native rates beat grid Transformer and GRU-D\n   by 0.06–0.08 macro-F1 under silent faults\n"
        "• Dempster stage gives the most useful uncertainty\n   (+0.043 macro-F1 at 90% coverage)\n"
        "• best fusion rule depends on redundancy:\n   attention if complementary, Dempster if redundant\n"
        "• corruption training: +0.07 / +0.28 macro-F1\n"
        "• learned reliability misses silent faults;\n   Dempster conflict flags them (AUROC 0.72)", fontsize=13, color=INK, va="top", linespacing=1.35)
fig.savefig(os.path.join(FIG, "graphical_abstract.png"), dpi=200)
fig.savefig(os.path.join(FIG, "graphical_abstract.pdf"))
print("ok")


