"""RELIA-Fuse v19b figures (v19 with every label clear of data and other labels): v17 layout + on-data notes, one cattle accent colour, result headlines. Same data and numbers as v15; redrawn in the style of top-journal figures:
7 pt text (8 pt bold panel letters), direct labels instead of legend boxes, one highlighted message per
figure with context in grey, short box labels with the detail left to the caption, grouped row labels.

usage:  python make_figs_v19.py  ROOT  KITS_CSV  [OUT]
  ROOT      folder IF_fusion (results/, results_p2/, runs/), e.g. RELIA_ROOT + r"/IF_fusion"
  KITS_CSV  kits53.csv
  OUT       output folder (default: figures_v19 next to this script)
"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, v7/, v8/, v9/, v10/
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr, t as tdist

ROOT, KITS = Path(sys.argv[1]), Path(sys.argv[2])
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).with_name("figures_v23b")
OUT.mkdir(parents=True, exist_ok=True)
CHECK = OUT / "_check_png"; CHECK.mkdir(exist_ok=True); (OUT / "svg").mkdir(exist_ok=True)
TW = 5.40                                     # elsarticle preprint \textwidth (390 pt)
names = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Arial" if "Arial" in names else "Liberation Sans"
INK, MID, LIGHT, FILL = "#000000", "#595959", "#B3B3B3", "#EDEDED"
BLUE, ORANGE, GREEN, VERM = "#0072B2", "#E69F00", "#009E73", "#D55E00"
ZONE, GRID, BAR, MINUS = "#F1F4F7", "#E6E6E6", "#C8C8C8", "\u2212"
FS = 7


def style():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": FONT, "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 3,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left",
        "axes.titlepad": 4, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
        "svg.fonttype": "none", "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})


def letter(fig, ax, s, dx_in=-0.42, dy_in=0.10):
    """bold lower-case panel letter at a fixed offset (inches) from the axes' top-left corner"""
    bb = ax.get_position(); W, H = fig.get_size_inches()
    fig.text(bb.x0 + dx_in / W, bb.y1 + dy_in / H, s, fontsize=8, fontweight="bold", ha="left", va="bottom")


from matplotlib.collections import PathCollection, LineCollection
from matplotlib.text import Text
ISSUES = {}


def layout_check(fig, name, pad=1.0):
    """text vs text (whole figure); text vs markers, error bars and data lines (same axes)"""
    fig.canvas.draw(); R = fig.canvas.get_renderer(); dpi = fig.dpi
    T = [(t, Text.get_window_extent(t, R).expanded(1, 1)) for t in fig.findobj(Text)
         if t.get_visible() and t.get_text().strip() and t.get_figure() is not None]
    T = [(t, bb.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)) for t, bb in T]
    out = []
    lab = lambda t: t.get_text().replace("\n", " ")[:28]
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if T[i][1].overlaps(T[j][1]):
                out.append(f"text/text: '{lab(T[i][0])}' x '{lab(T[j][0])}'")
    for ax in fig.axes:
        mine = [(t, bb) for t, bb in T if t.axes is ax and t not in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels()
                and t is not ax.xaxis.label and t is not ax.yaxis.label and t is not ax.title and t is not getattr(ax, "_left_title", None)]
        if not mine:
            continue
        pts, segs = [], []
        for c in ax.collections:
            if isinstance(c, PathCollection) and len(c.get_offsets()):
                xy = c.get_offset_transform().transform(c.get_offsets()); sz = np.resize(c.get_sizes(), len(xy))
                pts += [(x, y, np.sqrt(s_) / 2 * dpi / 72) for (x, y), s_ in zip(xy, sz)]
            elif isinstance(c, LineCollection):
                segs += [c.get_transform().transform(sg) for sg in c.get_segments() if len(sg) > 1]
        for ln in ax.lines:
            xy = ln.get_transform().transform(ln.get_xydata())
            if len(xy) > 1:
                segs.append(xy)
            if ln.get_marker() not in (None, "None", "", " "):
                pts += [(x, y, ln.get_markersize() / 2 * dpi / 72) for x, y in xy]
        for t, bb in mine:
            for x, y, r in pts:
                if bb.x0 - r < x < bb.x1 + r and bb.y0 - r < y < bb.y1 + r:
                    out.append(f"text/marker: '{lab(t)}'"); break
            for sg in segs:
                hit = False
                for (x0, y0), (x1, y1) in zip(sg[:-1], sg[1:]):
                    q = np.linspace(0, 1, 60); xs, ys = x0 + q * (x1 - x0), y0 + q * (y1 - y0)
                    if np.any((xs > bb.x0) & (xs < bb.x1) & (ys > bb.y0) & (ys < bb.y1)):
                        hit = True; break
                if hit:
                    out.append(f"text/line: '{lab(t)}'"); break
    ISSUES[name] = sorted(set(out))
    print(f"[layout] {name}: {len(ISSUES[name])} issue(s)", *ISSUES[name], sep="\n    ")


AUDIT = {}


def audit(fig, name):
    """alignment facts in inches from the figure's bottom-left: axes boxes, bold/large texts, rectangles, font sizes, line widths"""
    fig.canvas.draw(); R = fig.canvas.get_renderer(); dpi = fig.dpi
    inch = lambda bb: [round(v / dpi, 3) for v in (bb.x0, bb.y0, bb.x1, bb.y1)]
    d = dict(size=[round(v, 3) for v in fig.get_size_inches()], axes=[], texts=[], rects=[], fonts=set(), lws=set())
    for ax in fig.axes:
        if ax.axison:
            d["axes"].append(inch(ax.get_window_extent(R)))
        for r in ax.patches:
            if isinstance(r, Rectangle) and r.get_width() > 0 and ax.axison is False:
                d["rects"].append(inch(r.get_window_extent(R)))
        for ln in ax.lines:
            d["lws"].add(round(ln.get_linewidth(), 2))
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            d["fonts"].add(round(t.get_fontsize(), 1))
            if t.get_fontweight() in ("bold", 700) or t.get_fontsize() > FS:
                d["texts"].append((t.get_text()[:30], inch(Text.get_window_extent(t, R)), t.get_fontsize()))
    pads = []
    for ax in fig.axes:
        if ax.axison:
            continue
        rects = [r.get_window_extent(R) for r in ax.patches if isinstance(r, Rectangle) and r.get_width() > 0]
        for t in ax.texts:
            if not t.get_text().strip():
                continue
            tb = Text.get_window_extent(t, R); cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
            for rb in rects:
                if rb.x0 < cx < rb.x1 and rb.y0 < cy < rb.y1:
                    pads.append((round(min(tb.x0 - rb.x0, rb.x1 - tb.x1, tb.y0 - rb.y0, rb.y1 - tb.y1) / dpi, 3), t.get_text()[:30]))
    d["min_box_pad"] = sorted(pads)[:4]
    d["fonts"] = sorted(d["fonts"]); d["lws"] = sorted(d["lws"]); AUDIT[name] = d


def save(fig, name, tight=True):
    layout_check(fig, name); audit(fig, name)
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else dict(bbox_inches=None)
    fig.savefig(OUT / f"{name}.pdf", **kw); fig.savefig(OUT / "svg" / f"{name}.svg", **kw); fig.savefig(CHECK / f"{name}.png", dpi=220, **kw)
    if name == "graphical_abstract":
        fig.savefig(OUT / "graphical_abstract.png", dpi=300, **kw)
    plt.close(fig)


# =========================================================== data: 53 kits
kits = pd.read_csv(KITS)
kits["grp"] = np.where(kits.domain == "human", "human", kits.dataset.str.replace(r"arm20[ce]", "arm20", regex=True))
cat = kits[kits.domain != "human"].copy()
rho = spearmanr(cat.Syn, cat.gap).correlation
cat["tie"] = cat.gap.abs() < 0.001
cat["right"] = np.sign(cat.Syn) == -np.sign(cat.gap)
dec = cat[~cat.tie]
miss = dec[~dec.right]; tie = cat[cat.tie]
short = []
for is_cattle in (True, False):
    g = kits[(kits.domain != "human") == is_cattle]
    best = g[["F_dempster", "F_attention"]].max(axis=1)
    short.append([(best - np.where(g.Syn < 0, g.F_dempster, g.F_attention)).mean(), (best - g.F_dempster).mean(), (best - g.F_attention).mean()])
print(f"[check] cattle Spearman {rho:.2f} (n={len(cat)}); decided right {dec.right.sum()}/{len(dec)}; ties {len(tie)}; "
      f"shortfall cattle {np.round(short[0], 3).tolist()}, human {np.round(short[1], 3).tolist()}")
print("[check] miss:", miss[["dataset", "kit", "Syn", "gap"]].round(4).values.tolist(), " tie:", tie[["dataset", "kit", "Syn", "gap"]].round(4).values.tolist())
# one cattle accent colour; farms told apart by marker shape and direct labels; human kits are grey context
DS = {"human": ("#BDBDBD", "o", 5), "mmcows": (BLUE, "o", 22), "ufro": (BLUE, "s", 19), "arm20": (BLUE, "D", 16)}
DARKB = "#004B7A"


def fmt(v, d=2):
    return f"{v:.{d}f}".replace("-", MINUS)


XL, YL = (-0.15, 0.18), (-0.165, 0.30)


def kit_scatter(a, cis=True, scale=1.0, zones=True):
    xl, yl = XL, YL
    if zones:   # the two quadrants where the sign rule picks the better rule
        a.add_patch(Rectangle((xl[0], 0), -xl[0], yl[1], fc=ZONE, ec="none", zorder=0))
        a.add_patch(Rectangle((0, yl[0]), xl[1], -yl[0], fc=ZONE, ec="none", zorder=0))
    a.axhline(0, color=INK, lw=0.5, zorder=1); a.axvline(0, color=MID, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for g in ["human", "mmcows", "ufro", "arm20"]:
        s = kits[kits.grp == g]; col, mk, sz = DS[g]
        if cis and g != "human":
            a.errorbar(s.Syn, s.gap, xerr=[s.Syn - s.Syn_lo, s.Syn_hi - s.Syn], yerr=[s.gap - s.gap_lo, s.gap_hi - s.gap],
                       fmt="none", ecolor="#A9CCE6", elinewidth=0.35, zorder=2)
        a.scatter(s.Syn, s.gap, s=sz * scale, marker=mk, color=col, edgecolor="white" if g != "human" else "none",
                  linewidth=0.45, zorder=3 if g == "human" else 4)
    a.set_xlim(*xl); a.set_ylim(*yl); a.set_yticks([-0.1, 0, 0.1, 0.2]); a.set_xticks([-0.1, 0, 0.1])
    a.set_yticklabels([fmt(v, 1) if v else "0" for v in [-0.1, 0, 0.1, 0.2]])
    a.set_xticklabels([fmt(v, 1) if v else "0" for v in [-0.1, 0, 0.1]])


def _obstacles(fig, a):
    """display-space obstacles in axes a: marker discs and sampled error-bar / reference-line points"""
    fig.canvas.draw(); dpi = fig.dpi; discs, pts = [], []
    for c in a.collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()):
            xy = c.get_offset_transform().transform(c.get_offsets()); sz = np.resize(c.get_sizes(), len(xy))
            discs += [(x, y, np.sqrt(s_) / 2 * dpi / 72) for (x, y), s_ in zip(xy, sz)]
        elif isinstance(c, LineCollection):
            for sg in c.get_segments():
                d = c.get_transform().transform(sg)
                for (x0, y0), (x1, y1) in zip(d[:-1], d[1:]):
                    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 2; q = np.linspace(0, 1, n)
                    pts.append(np.c_[x0 + q * (x1 - x0), y0 + q * (y1 - y0)])
    for ln in a.lines:
        d = ln.get_transform().transform(ln.get_xydata())
        for (x0, y0), (x1, y1) in zip(d[:-1], d[1:]):
            n = int(max(abs(x1 - x0), abs(y1 - y0))) + 2; q = np.linspace(0, 1, n)
            pts.append(np.c_[x0 + q * (x1 - x0), y0 + q * (y1 - y0)])
    return np.array(discs), (np.vstack(pts) if pts else np.zeros((0, 2)))


def place_labels(fig, a, items, fixed=(), pad=3.0, strict=True, _state=None):
    """Put each label in empty space nearest its anchor points, with a straight leader.
    items: (text, anchors [(x, y), ...], colour, leader?)  The label box may not touch any marker,
    error bar, reference line, other label or leader; its leader may not cross another label or marker."""
    discs, pts = _obstacles(fig, a); R = fig.canvas.get_renderer()
    ab = a.get_window_extent(R)
    boxes, leaders = _state if _state else ([t.get_window_extent(R) for t in fixed], [])
    gx = np.linspace(ab.x0, ab.x1, 70); gy = np.linspace(ab.y0, ab.y1, 60)
    for txt, anchors, col, lead in items:
        t = a.text(0, 0, txt, fontsize=FS, color=col, ha="center", va="center", linespacing=1.0)
        e = t.get_window_extent(R); w, h = e.width / 2 + pad, e.height / 2 + pad; t.remove()
        A = a.transData.transform(np.array(anchors, float)); best = None
        for cx in gx:
            for cy in gy:
                x0, x1, y0, y1 = cx - w, cx + w, cy - h, cy + h
                if x0 < ab.x0 + 2 or x1 > ab.x1 - 2 or y0 < ab.y0 + 2 or y1 > ab.y1 - 2:
                    continue
                if len(discs) and np.any((discs[:, 0] + discs[:, 2] > x0) & (discs[:, 0] - discs[:, 2] < x1) &
                                         (discs[:, 1] + discs[:, 2] > y0) & (discs[:, 1] - discs[:, 2] < y1)):
                    continue
                if np.any((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)):
                    continue
                if any(b.x1 > x0 and b.x0 < x1 and b.y1 > y0 and b.y0 < y1 for b in boxes):
                    continue
                if any(np.any((L[:, 0] > x0) & (L[:, 0] < x1) & (L[:, 1] > y0) & (L[:, 1] < y1)) for L in leaders):
                    continue
                for ax_, ay_ in A:
                    ex, ey = np.clip(ax_, x0, x1), np.clip(ay_, y0, y1)          # leader starts at the box edge
                    dist = np.hypot(ax_ - ex, ay_ - ey)
                    if best is not None and dist >= best[0]:
                        continue
                    q = np.linspace(0, 1, 40)[:, None]; L = np.c_[ex, ey] + q * np.c_[ax_ - ex, ay_ - ey]
                    far = np.hypot(L[:, 0] - ax_, L[:, 1] - ay_) > 6
                    if len(discs) and strict:
                        dd = np.hypot(L[far, 0, None] - discs[None, :, 0], L[far, 1, None] - discs[None, :, 1]) < discs[None, :, 2] + 1
                        if dd.any():
                            continue
                    if any(np.any((L[:, 0] > b.x0) & (L[:, 0] < b.x1) & (L[:, 1] > b.y0) & (L[:, 1] < b.y1)) for b in boxes):
                        continue
                    best = (dist, cx, cy, ax_, ay_, L)
        if best is None and strict:          # small panels: let a thin leader pass a marker rather than fail
            place_labels(fig, a, [(txt, anchors, col, lead)], list(fixed) + [Text()] * 0, pad, strict=False, _state=(boxes, leaders))
            continue
        assert best is not None, f"no free place for {txt!r}"
        dist, cx, cy, ax_, ay_, L = best
        inv = a.transData.inverted(); xt = inv.transform((cx, cy)); xa = inv.transform((ax_, ay_))
        lk = dict(arrowstyle="-", color=col, lw=0.4, shrinkA=0, shrinkB=2.5) if lead and dist > 4 else None
        an = a.annotate(txt, xy=xa, xytext=xt, color=col, fontsize=FS, ha="center", va="center", linespacing=1.0, arrowprops=lk)
        boxes.append(matplotlib.transforms.Bbox.from_extents(cx - w, cy - h, cx + w, cy + h)); leaders.append(L)


def corner_labels(a, zones=True, human_key=False):
    """direction cues and zone labels sit in the four empty corners"""
    k = dict(transform=a.transAxes, fontsize=FS, color=MID)
    out = [a.text(0.985, 0.975, "Dempster better ↑", ha="right", va="top", **k),
           a.text(0.015, 0.025, "Attention better ↓", ha="left", va="bottom", **k)]
    if human_key:          # grey context dots keyed once, under the direction cue
        out.append(a.text(0.985, 0.895, "Human activity kits (36)", ha="right", va="top", **k))
        fig_ = a.figure; fig_.canvas.draw(); bb = out[-1].get_window_extent(fig_.canvas.get_renderer())
        xk, yk = a.transAxes.inverted().transform((bb.x0 - 5, (bb.y0 + bb.y1) / 2))
        a.scatter([xk], [yk], s=DS["human"][2], color=DS["human"][0], transform=a.transAxes, clip_on=False, zorder=5)
    if zones:
        k.update(style="italic")
        out += [a.text(0.015, 0.975, "sign rule right", ha="left", va="top", **k),
                a.text(0.985, 0.025, "sign rule right", ha="right", va="bottom", **k)]
    return out


def kit_notes(fig, a, fixed, notes=True):
    """farms (n kits), human kits, the one miss and the tie, placed by place_labels"""
    pts = lambda g: list(zip(kits[kits.grp == g].Syn, kits[kits.grp == g].gap))
    nm = (["UFRO-Collar, pasture (9)", "MmCows, barn (6)", "Arm20, pasture (2)", "Human activity (36 kits)"] if notes else
          ["UFRO-Collar (9)", "MmCows (6)", "Arm20 (2)", "Human (36)"])
    items = [(nm[0], pts("ufro"), DARKB, True), (nm[1], pts("mmcows"), DARKB, True),
             (nm[2], pts("arm20"), DARKB, True)] + ([] if notes else [(nm[3], pts("human"), MID, True)])
    if notes:
        m = miss.iloc[0]; t = tie.iloc[0]
        items = [("only miss", [(m.Syn, m.gap)], INK, True), ("tie", [(t.Syn, t.gap)], INK, True)] + items
    place_labels(fig, a, items, fixed)


def headline(a, title, sub, y=1.16, x=0.0):
    a.text(x, y, title, transform=a.transAxes, fontsize=FS + 1, fontweight="bold", ha="left", va="bottom")
    a.text(x, y - 0.015, sub, transform=a.transAxes, fontsize=FS, color=MID, ha="left", va="top")


# =========================================================== Fig. 2: synergy rule (textwidth; v21b)
# v21b: panel b is a dot plot with its own x scale per domain (cattle differences were too small to see on a shared
# 0-0.06 axis); every rule has the same mark, so the synergy rule no longer looks thinner; letters sit 0.17 in left
# of their headlines, so "b" is clear of panel a; the headline is true for every row ("best on cattle").
style()
W_, H_ = TW, 2.95
fig = plt.figure(figsize=(W_, H_))
fx = lambda inch: inch / W_; fy = lambda inch: inch / H_
AX0, AX1, AY0, AY1 = 0.45, 3.08, 0.38, 2.49          # panel a axes (inches)
a = fig.add_axes([fx(AX0), fy(AY0), fx(AX1 - AX0), fy(AY1 - AY0)])
kit_scatter(a, cis=True)
HL_Y = AY1 + 0.30                                      # headline baseline area (inches), same for both panels
LET_DX = 0.17                                          # letter-to-headline offset (inches), same for both panels
def headline_fig(x_in, title, sub):
    fig.text(fx(x_in), fy(HL_Y), title, fontsize=FS + 1, fontweight="bold", ha="left", va="bottom")
    fig.text(fx(x_in), fy(HL_Y - 0.035), sub, fontsize=FS, color=MID, ha="left", va="top")
def letter_fig(x_in, s):
    fig.text(fx(x_in - LET_DX), fy(HL_Y), s, fontsize=8, fontweight="bold", ha="left", va="bottom")
A_HX = 0.20
headline_fig(A_HX, "The sign of synergy picks the fusion rule",
             f"Cattle: Spearman $\\rho$ = {fmt(rho)}; right rule in {dec.right.sum()} of {len(dec)} decided kits")
letter_fig(A_HX, "a")
a.set_xlabel("Synergy index Syn (computed before training)")
a.set_ylabel("Dempster minus attention (macro-F1)")
# the only miss and the tie get a thin ring so their labels point at one unmistakable marker
for _, r_ in pd.concat([miss, tie]).iterrows():
    a.scatter([r_.Syn], [r_.gap], s=70, facecolor="none", edgecolor=INK, linewidth=0.6, zorder=6)
kit_notes(fig, a, corner_labels(a, human_key=True))
# panel b: one dot per rule, own x scale per domain
B_HX = 3.43
headline_fig(B_HX, "Synergy rule best on cattle", "shortfall in macro-F1; lower = better")
letter_fig(B_HX, "b")
rules = ["Synergy rule", "Always Dempster", "Always attention"]
BX0, BX1 = 4.28, 5.18
SUBH, GAP = 0.81, 0.42                                  # equal sub-panel heights; the gap holds tick labels + title
panels_b = [("Cattle (17 kits)", 0, (AY0 + SUBH + GAP, AY0 + 2 * SUBH + GAP), 0.03, [0, 0.01, 0.02, 0.03]),
            ("Human (36 kits)", 1, (AY0, AY0 + SUBH), 0.06, [0, 0.02, 0.04, 0.06])]
for gname, gi, (y0, y1), xmax, ticks in panels_b:
    bb = fig.add_axes([fx(BX0), fy(y0), fx(BX1 - BX0), fy(y1 - y0)])
    for k in range(3):
        v = short[gi][k]; col = BLUE if k == 0 else BAR
        bb.plot([0, v], [k, k], color=col, lw=1.4, solid_capstyle="butt", zorder=2)
        bb.scatter([v], [k], s=22, color=BLUE if k == 0 else "#9A9A9A", edgecolor="white", linewidth=0.4, zorder=3)
        bb.annotate(f"{v:.3f}", (v, k), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=FS,
                color=INK if k == 0 else MID, fontweight="bold" if k == 0 else "normal")
    bb.set_ylim(2.6, -0.6); bb.set_yticks([0, 1, 2], rules); bb.tick_params(axis="y", length=0, pad=3)
    bb.spines["left"].set_visible(False)
    bb.set_xlim(0, xmax); bb.set_xticks(ticks, ["0" if t == 0 else f"{t:g}" for t in ticks])
    bb.grid(axis="x", color=GRID, lw=0.5); bb.set_axisbelow(True)
    fig.text(fx(B_HX), fy(y1 + 0.05), gname, fontsize=FS, fontweight="bold", ha="left", va="bottom")
    if gi == 1:
        bb.set_xlabel("Shortfall vs better rule")
save(fig, "fig2_synergy_rule")

# =========================================================== graphical abstract (textwidth, 2.5:1)
style()
fig = plt.figure(figsize=(TW, 2.16))
ax = fig.add_axes([0, 0, 0.46, 1]); ax.set_xlim(0, 0.46 * TW); ax.set_ylim(0, 2.16); ax.axis("off")


def gbox(x0, y0, x1, y1, txt, fc="white", ec=INK, lw=0.6, fw="normal"):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, txt, ha="center", va="center", fontsize=FS, linespacing=1.3, zorder=3, fontweight=fw)


def garr(x0, y0, x1, y1, col=INK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", color=col, lw=0.6, shrinkA=0, shrinkB=0))


cx = 0.46 * TW / 2
ax.text(0.12, (0.19 + 1.12 * 0.66) * 2.16, "Which fusion rule for this cattle sensor kit?", fontsize=FS + 1, fontweight="bold", ha="left", va="bottom")
gbox(0.12, 1.42, 2.36, 1.82, "Collar, UWB position, ankle, temperature\n(10 Hz to 1 reading per min)")
garr(cx, 1.42, cx, 1.24)
gbox(0.12, 0.84, 2.36, 1.24, "Synergy index Syn, from boosted trees,\nbefore any fusion network is trained", ec=BLUE, lw=1.0)
garr(cx - 0.55, 0.84, cx - 0.55, 0.66); garr(cx + 0.55, 0.84, cx + 0.55, 0.66)
ax.text(cx - 0.55, 0.50, "Syn < 0\nmultiply opinions\n(Dempster's rule)", ha="center", va="center", fontsize=FS, linespacing=1.3)
ax.text(cx + 0.55, 0.50, "Syn > 0\nlearn interactions\n(attention)", ha="center", va="center", fontsize=FS, linespacing=1.3)
ax.text(0.12, 0.10, "Pre-registered: right rule in 12 of 14 cattle kits, 3 farms", fontsize=FS, ha="left", va="center", color=MID)
a = fig.add_axes([0.575, 0.19, 0.405, 0.66])
kit_scatter(a, cis=False, zones=False); kit_notes(fig, a, corner_labels(a, zones=False), notes=False)
headline(a, f"Cattle: $\\rho$ = {fmt(rho)}", f"right in {dec.right.sum()} of {len(dec)} decided kits", y=1.12)
a.set_xlabel("Synergy index Syn"); a.set_ylabel("Dempster minus attention")
save(fig, "graphical_abstract", tight=False)

# =========================================================== Fig. 1 schematic (textwidth), two panels
def box(ax, x0, y0, x1, y1, txt, fc="white", ec=INK, lw=0.6, ls="-", fs=FS, ln=1.25, col=INK):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, txt, ha="center", va="center", fontsize=fs, linespacing=ln, zorder=3, color=col)


def line(ax, pts, head=True, col=INK, ls="-"):
    xs, ys = zip(*pts)
    if len(pts) > 2 or not head:
        ax.plot(xs[:-1] if head else xs, ys[:-1] if head else ys, color=col, lw=0.6, ls=ls, zorder=1, solid_capstyle="butt")
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1, arrowprops=dict(
            arrowstyle="-|>,head_length=0.3,head_width=0.14", color=col, lw=0.6, ls=ls, shrinkA=0, shrinkB=0))


style()
W = TW; HA, HB, GAP = 2.05, 0.92, 0.12
fig = plt.figure(figsize=(W, HA + HB + GAP)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, HA + HB + GAP); ax.axis("off")
top = HA + HB + GAP
# ---- panel a: fusion model
ax.text(0.0, top - 0.02, "a", fontsize=8, fontweight="bold", va="top")
ax.text(0.16, top - 0.02, "One window of one cow: each sensor stays at its own rate", fontsize=FS + 1, va="top", fontweight="bold")
cols_x = [(0.03, 1.04), (1.20, 2.23), (2.39, 2.96), (3.12, 4.24), (4.40, 5.38)]   # equal 0.16 in gaps
heads = ["Sensor streams", "Native-rate encoder\n(value, age, gap)", "Evidential\nhead", "Reliability-aware fusion", "Output"]
yh = top - 0.27
for (x0, x1), h in zip(cols_x, heads):
    ax.text((x0 + x1) / 2, yh, h, ha="center", va="center", fontsize=FS, color=MID, linespacing=1.1)
rows = [("Neck IMU, head,\npressure", "10 Hz", "Conv"), ("UWB position,\nneck temp.", "1 per 15 s", "Linear"),
        ("Ankle, core\ntemp., THI", "1 per min", "Linear")]
ys = [top - 0.62, top - 1.08, top - 1.54]; hh = 0.195
for (nm, rate, stem), y in zip(rows, ys):  # sensor box, encoder box, arrow into the shared head
    (x0, x1) = cols_x[0]
    ax.add_patch(Rectangle((x0, y - hh), x1 - x0, 2 * hh, fc="white", ec=INK, lw=0.6, zorder=2))
    ax.text((x0 + x1) / 2, y + 0.065, nm, ha="center", va="center", fontsize=FS, linespacing=1.1, zorder=3)
    ax.text((x0 + x1) / 2, y - 0.112, rate, ha="center", va="center", fontsize=FS, color=MID, zorder=3)
    line(ax, [(cols_x[0][1], y), (cols_x[1][0], y)])
    box(ax, cols_x[1][0], y - hh, cols_x[1][1], y + hh, f"{stem} tokens $\\rightarrow z_m$", fc=FILL)
    line(ax, [(cols_x[1][1], y), (cols_x[2][0], y)])
# one evidential head shared by the three rows (one opinion per sensor)
H0, H1 = cols_x[2]
box(ax, H0, ys[2] - hh, H1, ys[0] + hh, "", fc=FILL)
hc = (H0 + H1) / 2
ax.text(hc, ys[0] + 0.02, "Dirichlet\nopinion\nper sensor", ha="center", va="center", fontsize=FS, linespacing=1.2, zorder=3)
# a subjective opinion drawn as a point in the belief simplex (corners: class beliefs b1, b2 and uncertainty u)
tw_, th_ = 0.34, 0.30; tb = ys[1] - 0.16; tri = np.array([[hc - tw_ / 2, tb], [hc + tw_ / 2, tb], [hc, tb + th_]])
ax.add_patch(matplotlib.patches.Polygon(tri, closed=True, fc="white", ec=MID, lw=0.5, zorder=3))
bary = np.array([0.55, 0.15, 0.30]); pt = bary @ tri
ax.plot([pt[0], tri[2, 0]], [pt[1], tri[2, 1]], color=LIGHT, lw=0.4, ls=(0, (1.5, 1)), zorder=3)
ax.scatter([pt[0]], [pt[1]], s=9, color=BLUE, zorder=4, lw=0)
ax.text(tri[0, 0] - 0.01, tb - 0.035, "$b_1$", ha="center", va="top", fontsize=FS - 1, color=MID, zorder=3)
ax.text(tri[1, 0] + 0.01, tb - 0.035, "$b_2$", ha="center", va="top", fontsize=FS - 1, color=MID, zorder=3)
ax.text(hc, tb + th_ + 0.025, "$u$", ha="center", va="bottom", fontsize=FS - 1, color=MID, zorder=3)
ax.text(hc, ys[2] - 0.02, "$\\alpha_m$, $u_m$", ha="center", va="center", fontsize=FS, zorder=3)
F0, F1 = cols_x[3]; fc_ = (F0 + F1) / 2
box(ax, F0, ys[0] - hh, F1, ys[0] + hh, "(i) Reliability-gated\nattention $\\rightarrow \\alpha_A$", fc=FILL, ln=1.15)
box(ax, F0, ys[1] - hh, F1, ys[1] + hh, "Reliability $r_m$\n(0 if absent)", fc=FILL, ln=1.15)
box(ax, F0, ys[2] - hh, F1, ys[2] + hh, "(ii) Shafer discounting\n$\\tilde b_m = r_m\\, b_m$", ln=1.15)
for y in ys:                                   # every fusion box receives all opinions
    line(ax, [(H1, y), (F0, y)])
line(ax, [(fc_, ys[1] + hh), (fc_, ys[0] - hh)]); line(ax, [(fc_, ys[1] - hh), (fc_, ys[2] + hh)])
O0, O1 = cols_x[4]; oc = (O0 + O1) / 2
box(ax, O0, ys[1] - hh, O1, ys[1] + hh, "", lw=1.0)
ax.text(oc + 0.10, ys[1], "Dempster's rule", ha="center", va="center", fontsize=FS, zorder=3)
ax.text(oc - 0.40, ys[1], "\u2295", ha="center", va="center", fontsize=FS + 1, family="DejaVu Sans", zorder=3)   # combination symbol
box(ax, O0, ys[2] - hh, O1, ys[2] + hh, "Fused $\\alpha_F$: class\nand uncertainty $u_F$", ln=1.15)
box(ax, O0, ys[0] - hh, O1, ys[0] + hh, "Fault score\n(Dempster conflict)", ls=(0, (3, 2)), ln=1.15)
xm = (cols_x[3][1] + cols_x[4][0]) / 2
line(ax, [(F1, ys[0]), (xm, ys[0]), (xm, ys[1] + 0.07), (O0, ys[1] + 0.07)])
line(ax, [(F1, ys[2]), (xm, ys[2]), (xm, ys[1] - 0.07), (O0, ys[1] - 0.07)])
line(ax, [(oc, ys[1] - hh), (oc, ys[2] + hh)])
line(ax, [(O0 + 0.18, ys[1] + hh), (O0 + 0.18, ys[0] - hh)], ls=(0, (2, 1.5)))
# training-time corruption: a bracket under encoder + head columns
yb_ = ys[2] - hh - 0.10
ax.plot([cols_x[1][0], cols_x[1][0], cols_x[2][1], cols_x[2][1]], [yb_ + 0.04, yb_, yb_, yb_ + 0.04], color=MID, lw=0.5)
ax.text((cols_x[1][0] + cols_x[2][1]) / 2, yb_ - 0.04, "trained with corruption M1–M5 on token masks (M6 unseen)",
        ha="center", va="top", fontsize=FS, color=MID, style="italic")
# ---- panel b: rule choice
yB = HB
ax.plot([0.0, W], [yB + GAP / 2, yB + GAP / 2], color=LIGHT, lw=0.4)
ax.text(0.0, yB - 0.02, "b", fontsize=8, fontweight="bold", va="top")
ax.text(0.16, yB - 0.02, "Choosing the rule for a sensor kit, before any fusion network is trained", fontsize=FS + 1, va="top", fontweight="bold")
yc = 0.40
(_, K1), (B0, _), (_, B1), (S0, S1), (T0, _) = cols_x            # panel b sits on panel a's column grid
XM = (S1 + T0) / 2; GK, GB = (K1 + B0) / 2 - K1, (B1 + S0) / 2 - B1
box(ax, 0.03, yc - 0.26, K1, yc + 0.26, "Sensor kit $S$,\nlabelled windows\nfrom a few animals", ln=1.2)
line(ax, [(K1, yc), (K1 + GK, yc)], head=False); ax.plot([K1 + GK] * 2, [yc - 0.18, yc + 0.18], color=INK, lw=0.6)
line(ax, [(K1 + GK, yc + 0.18), (B0, yc + 0.18)]); line(ax, [(K1 + GK, yc - 0.18), (B0, yc - 0.18)])
box(ax, B0, yc + 0.18 - 0.13, B1, yc + 0.18 + 0.13, "Joint boosted trees on all of $S$", fc=FILL)
box(ax, B0, yc - 0.18 - 0.13, B1, yc - 0.18 + 0.13, "Product of per-sensor boosted trees", fc=FILL)
line(ax, [(B1, yc + 0.18), (B1 + GB, yc + 0.18)], head=False); line(ax, [(B1, yc - 0.18), (B1 + GB, yc - 0.18)], head=False)
ax.plot([B1 + GB] * 2, [yc - 0.18, yc + 0.18], color=INK, lw=0.6); line(ax, [(B1 + GB, yc), (S0, yc)])
box(ax, S0, yc - 0.26, S1, yc + 0.26, "Syn = macro-F1 (joint)\n$-$ macro-F1 (product)", ec=BLUE, lw=1.0, ln=1.25)
line(ax, [(S1, yc), (XM, yc)], head=False); ax.plot([XM, XM], [yc - 0.18, yc + 0.18], color=INK, lw=0.6)
line(ax, [(XM, yc + 0.18), (T0, yc + 0.18)]); line(ax, [(XM, yc - 0.18), (T0, yc - 0.18)])
ax.text(T0 + 0.04, yc + 0.18, "Attention\n(Syn > 0)", ha="left", va="center", fontsize=FS, linespacing=1.15)
ax.text(T0 + 0.04, yc - 0.18, "Dempster's rule\n(Syn < 0)", ha="left", va="center", fontsize=FS, linespacing=1.15)
save(fig, "fig1_overview", tight=False)


# =========================================================== supplement: robustness curves
def load(R, pat):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, pat)))])
    d["method"] = d.method.str.replace("_lf1.0", "")
    return d.drop_duplicates(["method", "fold", "model_seed", "scenario", "severity", "seed"])


# families: native-rate (blues), resampled grid (oranges), features (grey); ablation dashed black
METHODS = [("relia3", "RELIA-Fuse", "#0072B2", "o", "-", 1.7, "Native rate"),
           ("equal", "Equal-Att", "#56B4E9", "s", (0, (3.5, 1.5)), 0.8, "Native rate"),
           ("concat", "Concat", "#56B4E9", "^", (0, (1, 1.2)), 0.9, "Native rate"),
           ("tmc", "TMC", "#56B4E9", "D", (0, (4, 1.2, 1, 1.2)), 0.8, "Native rate"),
           ("grid_tf", "Grid Transformer", "#E69F00", "v", "-", 0.8, "Resampled grid"),
           ("grud", "GRU-D", "#B35806", "P", "-", 0.8, "Resampled grid"),
           ("gbm", "Features + GBM", "#9A9A9A", "X", "-", 0.8, "Other"),
           ("noaug", "RELIA-Fuse v1,\nno corruption training", "#000000", None, (0, (3, 1.6)), 0.9, "Other")]
TITLES = {"M1": "M1 animal-level kit loss", "M2": "M2 burst dropout", "M3": "M3 zone-dependent UWB loss",
          "M4": "M4 rate degradation", "M5": "M5 whole-modality removal", "M6": "M6 silent faults (unseen)"}
checks, units = {}, {}
for P2 in (False, True):
    R = ROOT / ("results_p2" if P2 else "results")
    df = load(R, "scen_*.csv")
    if glob.glob(str(R / "m6_*.csv")):
        d6 = load(R, "m6_*.csv"); df = pd.concat([df, d6[d6.scenario == "M6"]])
    clean = df[df.scenario == "clean"].groupby("method").macro_f1.mean()
    titles = dict(TITLES, **({"M5": "M5 modality removal (60 s)"} if P2 else {}))
    scs = [s for s in ["M1", "M2", "M3", "M4", "M5", "M6"] if s in df.scenario.unique()]
    nc = 3 if len(scs) > 4 else 2
    Wd = TW if not P2 else 0.85 * TW
    style()
    fig, axs = plt.subplots(2, nc, figsize=(Wd, 3.55 if not P2 else 3.75), sharey=False, sharex=True)
    for ax, sc in zip(axs.flat, scs):
        lo_hi = []
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        for key, lab, col, mk, ls, lw, fam in METHODS[::-1]:
            s = df[(df.method == key) & (df.scenario == sc)]
            if s.empty or key not in clean:
                continue
            g = s.groupby("severity").macro_f1.mean()
            x = np.r_[0, g.index.values] * 100; y = np.r_[clean[key], g.values]
            ax.plot(x, y, color=col, lw=lw, ls=ls, marker=mk, ms=2.8 if key != "relia3" else 3.4,
                    mfc="white" if key == "relia3" else col, mec=col, mew=0.6, zorder=5 if key == "relia3" else 3)
            if key == "relia3":
                checks[("p2" if P2 else "mm", sc)] = np.round(y, 3).tolist()
                # 95% CI across held-out units (cows / subjects); seeds averaged within each unit first
                cl = df[(df.method == key) & (df.scenario == "clean")].groupby("fold").macro_f1.mean()
                per = s.groupby(["severity", "fold"]).macro_f1.mean().unstack()
                U = pd.concat([cl.rename(0.0).to_frame().T, per]).dropna(axis=1)
                n_u = U.shape[1]; half = tdist.ppf(0.975, n_u - 1) * U.std(axis=1, ddof=1) / np.sqrt(n_u)
                ax.fill_between(np.r_[U.index.values] * 100, U.mean(axis=1) - half, U.mean(axis=1) + half, color=col, alpha=0.16, lw=0, zorder=1)
                units[("p2" if P2 else "mm")] = (n_u, int(s.model_seed.nunique()), int(s.seed.nunique()))
                lo_hi.append((U.mean(axis=1) - half).min()); lo_hi.append((U.mean(axis=1) + half).max())
            lo_hi.append(y.min()); lo_hi.append(y.max())
        ax.set_title(titles[sc]); ax.set_xticks([0, 30, 50, 70, 90] if False else [0, 10, 30, 50, 70, 90])
        lo, hi = min(lo_hi), max(lo_hi); rng = hi - lo        # each panel zoomed to its own data
        stp = 0.05 if rng <= 0.2 else (0.1 if rng <= 0.45 else 0.2)
        y0_, y1_ = np.floor((lo - 0.01) / stp) * stp, np.ceil((hi + 0.01) / stp) * stp
        ax.set_ylim(y0_, y1_); ax.set_yticks(np.round(np.arange(y0_, y1_ + 1e-9, stp), 2)); ax.set_xlim(-4, 94)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f" if stp == 0.05 else "%.1f"))
    for ax in axs[-1]:
        ax.set_xlabel("Severity (%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Macro-F1")
    fig.subplots_adjust(left=0.085 if not P2 else 0.1, right=0.99, top=0.95, bottom=0.29 if not P2 else 0.31, hspace=0.42, wspace=0.24)
    # grouped key; each family starts exactly at a panel column's left edge (P2: two columns, "Other" under "Resampled grid")
    Hf = fig.get_size_inches()[1]; step = 0.114 / Hf; y0 = 0.656 / Hf
    colx = [ax_.get_position().x0 for ax_ in axs[0]]
    spots = {"Native rate": (colx[0], 0), "Resampled grid": (colx[1], 0), "Other": (colx[2], 0) if not P2 else (colx[1], 3)}
    for fam in ["Native rate", "Resampled grid", "Other"]:
        x0, r0 = spots[fam]
        fig.text(x0, y0 - step * r0, fam, fontsize=FS, fontweight="bold", ha="left", va="center")
        items = [m for m in METHODS if m[6] == fam]
        for ii, (key, lab, col, mk, ls, lw, _) in enumerate(items):
            yy = y0 - step * (r0 + ii + 1)
            lx = fig.add_axes([x0, yy - 0.01, 0.045, 0.02]); lx.axis("off"); lx.set_xlim(0, 1); lx.set_ylim(-1, 1)
            lx.plot([0, 1], [0, 0], color=col, lw=lw, ls=ls)
            if mk: lx.plot([0.5], [0], marker=mk, ms=2.8 if key != "relia3" else 3.4, mfc="white" if key == "relia3" else col, mec=col, mew=0.6, color=col)
            two = "\n" in lab          # wrap the long ablation label so it stays inside the panel width
            fig.text(x0 + 0.055, yy + (0.008 if two else 0), lab if two else lab.replace("\n", " "), fontsize=FS, ha="left",
                     va="top" if two else "center", linespacing=1.0)
    save(fig, "fig2_robustness_p2" if P2 else "fig2_robustness")
print("[check] RELIA-Fuse curves:", checks)
print("[check] CI units (held-out units, model seeds, test seeds):", units)

# =========================================================== supplement: reliability heat map, grouped rows
z = np.load(ROOT / "results" / "rel_relia2_lf1.0.npz")
rel = pd.DataFrame(z["vals"], index=z["keys"])
order = ["clean_0.0"] + [f"{s}_{v}" for s in ["M2", "M3", "M4"] for v in (0.1, 0.5, 0.9)]
rel = rel.loc[[r for r in order if r in rel.index]]
print("[check] reliability clean row:", np.round(rel.loc["clean_0.0"].values, 2).tolist(), " M2@0.9:", np.round(rel.loc["M2_0.9"].values, 2).tolist())
MODS = ["IMU", "Head", "Baro", "UWB", "Neck\ntemp.", "Ankle", "Core\ntemp.", "THI"]
style()
fig = plt.figure(figsize=(0.75 * TW, 2.55))
ax = fig.add_axes([0.31, 0.04, 0.56, 0.84])
# gaps between scenario groups: rows placed at y positions with spacing
ypos = [0] + [1.35 + i for i in range(3)] + [4.7 + i for i in range(3)] + [8.05 + i for i in range(3)]
cmap = plt.get_cmap("Blues")
for (i, r), y in zip(enumerate(rel.index), ypos):
    for j in range(8):
        v = rel.values[i, j]
        ax.add_patch(Rectangle((j, y), 1, 1, fc=cmap(v), ec="white", lw=0.8))
        ax.text(j + 0.5, y + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=FS, color="white" if v > 0.55 else INK)
ax.set_xlim(0, 8); ax.set_ylim(ypos[-1] + 1, 0)
ax.set_xticks(np.arange(8) + 0.5, MODS); ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
ax.set_yticks([y + 0.5 for y in ypos], ["Clean"] + ["10%", "50%", "90%"] * 3)
for s in ax.spines.values():
    s.set_visible(False)
for gname, y0 in [("M2 burst dropout", 1.35), ("M3 UWB zone loss", 4.7), ("M4 rate degradation", 8.05)]:
    ax.text(-1.55, y0 + 1.5, gname, ha="right", va="center", fontsize=FS, transform=ax.transData)
    ax.plot([-1.35, -1.35], [y0 + 0.1, y0 + 2.9], color=MID, lw=0.5, clip_on=False)
cax = fig.add_axes([0.895, 0.04, 0.025, 0.72])
cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=matplotlib.colors.Normalize(0, 1), ticks=[0, 0.5, 1])
cb.outline.set_visible(False); cax.tick_params(length=2, width=0.5)
cax.set_title("$r$", fontsize=FS, pad=3)
save(fig, "fig3_reliability")

# =========================================================== supplement: label efficiency, direct labels
le = []
for lf in ["0.1", "0.25", "1.0"]:
    for tag, lab in [("relia2", "No pre-training"), ("relia2_pt" if lf != "1.0" else "relia_pt", "With pre-training")]:
        for f in glob.glob(str(ROOT / "runs" / f"{tag}_lf{lf}_f*_s0" / "summary.json")):
            le.append(dict(frac=float(lf), kind=lab, f1=json.load(open(f))["test_f1"]))
le = pd.DataFrame(le)
print("[check] label efficiency means:", le.groupby(["kind", "frac"]).f1.mean().round(3).to_dict())
style()
fig, ax = plt.subplots(figsize=(0.5 * TW, 1.95))
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
for k, (lab, mfc, ls, col) in enumerate([("No pre-training", BLUE, "-", BLUE), ("With pre-training", "white", (0, (3, 1.5)), MID)]):
    g = le[le.kind == lab].groupby("frac").f1; m, s = g.mean(), g.std() / np.sqrt(g.count())
    xs = np.array(m.index) * 100 * (1 + (k - 0.5) * 0.07)
    xs = np.array(m.index) * 100
    ax.fill_between(xs, m.values - 1.96 * s.values, m.values + 1.96 * s.values, color=col, alpha=0.13 if k == 0 else 0.10, lw=0, zorder=1)
    ax.plot(xs, m.values, color=col, mfc=mfc, mec=col, marker="o" if k == 0 else "s", ms=3.5, lw=1.1, ls=ls, mew=0.8, zorder=3)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.1, marker="o", ms=3.5, mfc=BLUE, label="No pre-training"),
                   Line2D([], [], color=MID, lw=1.1, ls=(0, (3, 1.5)), marker="s", ms=3.5, mfc="white", label="With pre-training")],
          loc="upper left", handlelength=2.4, borderaxespad=0.3, labelspacing=0.4, fontsize=FS)
ax.set_xscale("log"); ax.set_xticks([10, 25, 100], ["10%", "25%", "100%"]); ax.minorticks_off(); ax.set_xlim(7, 135)
ax.set_xlabel("Labelled data used (share of 25 July)"); ax.set_ylabel("Macro-F1 (held-out cow)")
save(fig, "fig4_label_efficiency")
print("figures written to", OUT)

