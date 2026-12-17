"""v21 Inkscape finishing pass for Fig 1 and the graphical abstracts.
Input: the matplotlib SVG (made from the v20 script). Output: an Inkscape SVG with named layers and clean,
editable text, then PDF/PNG exported by Inkscape 1.2 itself. No data or numbers are touched.
Fixes done here (what a designer would do by hand in Inkscape):
  1. uneven line spacing inside multi-line labels (matplotlib spaces lines by glyph extents) -> one fixed leading per figure,
     each block kept centred where it was;
  2. maths labels split into one <tspan> per letter -> merged into editable word runs;
  3. the combining tilde in b~_m (renders detached in some viewers) -> a spacing tilde placed over the b;
  4. Inkscape layers (locked Background + Figure) with every object named in the Objects panel; drawing order unchanged.
usage: python inkscape_finish.py IN.svg OUT_BASENAME LEADING_PX [rate-block labels joined by |]"""
import re, subprocess, sys
import xml.etree.ElementTree as ET

SVG = "http://www.w3.org/2000/svg"; INK = "http://www.inkscape.org/namespaces/inkscape"
SOD = "http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd"; XL = "http://www.w3.org/1999/xlink"
for p, u in {"": SVG, "inkscape": INK, "sodipodi": SOD, "xlink": XL, "c2pa": "http://c2pa.org/manifest"}.items():
    ET.register_namespace(p, u)
q = lambda t: f"{{{SVG}}}{t}"

src, outbase, LEAD = sys.argv[1], sys.argv[2], float(sys.argv[3])
rate_words = set(sys.argv[4].split("|")) if len(sys.argv) > 4 and sys.argv[4] else set()
tree = ET.parse(src); root = tree.getroot()
TR = re.compile(r"translate\(([-\d.e]+)[ ,]([-\d.e]+)\)")

def line_y(t):
    m = TR.search(t.get("transform", "")) if t.get("transform", "").startswith("translate") else None
    return float(m.group(2)) if m else float(t.get("y"))

def set_y(t, y):
    tr = t.get("transform", "")
    if tr.startswith("translate"):
        m = TR.search(tr); t.set("transform", f"translate({m.group(1)} {y:.4f})")
    else:
        t.set("y", f"{y:.4f}")
        if tr.startswith("rotate"):
            t.set("transform", re.sub(r"rotate\(([-\d.]+) ([-\d.]+) [-\d.]+\)", lambda m: f"rotate({m.group(1)} {m.group(2)} {y:.4f})", tr))

def respace(lines):
    ys = [line_y(t) for t in lines]; c = (ys[0] + ys[-1]) / 2; n = len(lines)
    for i, t in enumerate(lines):
        set_y(t, c + (i - (n - 1) / 2) * LEAD)

parent = {c: p for p in root.iter() for c in p}
groups = [g for g in root.iter(q("g")) if re.fullmatch(r"text_\d+", g.get("id", ""))]
n_resp = n_merge = 0
# 1. leading: plain multi-line labels (one <text> per line); a rate line ("10 Hz") joins the label above it
plain = {g.get("id"): [t for t in g.findall(q("text"))] for g in groups}
order = [g.get("id") for g in groups]
used = set()
for i, gid in enumerate(order):
    lines = plain[gid]
    if not lines or gid in used: continue
    if i + 1 < len(order) and len(plain[order[i + 1]]) == 1 and (plain[order[i + 1]][0].text or "").strip() in rate_words:
        lines = lines + plain[order[i + 1]]; used.add(order[i + 1])
    if len(lines) > 1:
        respace(lines); n_resp += 1
# 2-3. maths labels: merge per-letter tspans into runs; fix the combining tilde
for g in groups:
    for t in g.iter(q("text")):
        sp = t.findall(q("tspan"))
        if len(sp) < 2: continue
        rows = []
        for s in sp:
            rows.append((float(s.get("y")), s.get("style"), float(s.get("x")), s.text or "", s))
        tilde = [r for r in rows if r[3] == "̃"]
        for r in tilde:                                   # put a spacing tilde centred over the letter beneath it
            base = min((x for x in rows if x[3] not in ("̃",) and abs(x[2] - r[2]) < 4), key=lambda x: abs(x[2] - r[2]), default=None)
            r[4].text = "˜"; r[4].set("x", f"{(base[2] if base else r[2]) + 0.6:.3f}"); r[4].set("y", f"{r[0] - 0.3:.3f}")
        keep = [r for r in rows if r[3] != "̃"]
        for r in keep: t.remove(r[4])
        keep.sort(key=lambda r: (r[0], r[1], r[2]))
        # merge letters on the same baseline+style whose gap to the previous letter is < 6 px
        runs = []
        for y, st, x, ch, el in keep:
            if runs and runs[-1]["y"] == y and runs[-1]["st"] == st and 0 <= x - runs[-1]["lastx"] < 6.0:
                runs[-1]["txt"] += ch; runs[-1]["lastx"] = x
            else:
                runs.append(dict(y=y, st=st, x=x, txt=ch, lastx=x))
        for r in runs:
            e = ET.SubElement(t, q("tspan"), {"x": f"{r['x']:.4f}", "y": f"{r['y']:.4f}", "style": r["st"]})
            parts = re.split("([\u2192\u2295])", r["txt"])   # Liberation Sans/Arial lack these glyphs: set them in DejaVu Sans
            e.text = parts[0]; n_merge += 1
            for sym, p in zip(parts[1::2], parts[2::2]):
                a = ET.SubElement(e, q("tspan"), {"style": "font-family: 'DejaVu Sans'"}); a.text = sym; a.tail = p
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); t.text = None
        for e in t: e.tail = None                          # no stray indentation rendered in a fallback font
# arrows in plain labels ("Dempster better \u2191"): Liberation Sans/Arial lack them, set them in DejaVu Sans
for t in root.iter(q("text")):
    if t.text and any(c in t.text for c in "\u2191\u2193\u2192\u2295") and len(t) == 0:
        txt = t.text; t.text = None; cur = None
        for ch in txt:
            if ch in "\u2191\u2193\u2192\u2295":
                cur = ET.SubElement(t, q("tspan"), {"style": "font-family: 'DejaVu Sans'"}); cur.text = ch
            elif cur is None: t.text = (t.text or "") + ch
            else: cur.tail = (cur.tail or "") + ch
# 4. layers
fig = root.find(q("g"))
def kind(el):
    i = el.get("id", "")
    if i.startswith("text_"): return "Text"
    if el.find(".//" + q("image")) is not None or i.startswith("image"): return "Image (3D render)"
    if i.startswith("patch_"):
        d = " ".join(p.get("d", "") for p in el.iter(q("path")))
        return "Boxes" if d.count("L") <= 5 and "C" not in d and "fill: none" not in ET.tostring(el, encoding="unicode")[:400] else "Connectors"
    return "Connectors"
def flatten(g, out):
    for c in list(g):
        if c.tag == q("g") and re.match(r"(figure|axes)_\d+", c.get("id", "")): flatten(c, out)
        else: out.append(c)
# drawing order is kept (so nothing moves in front of anything else); the page background gets its own locked layer and
# every object gets a readable name in Inkscape's Objects panel ("Text: Dempster's rule", "Box", "Connector", ...)
bg = ET.Element(q("g"), {"id": "layer_background", f"{{{INK}}}groupmode": "layer", f"{{{INK}}}label": "Background", "sodipodi:insensitive": "true"})
bg.attrib.pop("sodipodi:insensitive"); bg.set(f"{{{SOD}}}insensitive", "true")
main = ET.Element(q("g"), {"id": "layer_figure", f"{{{INK}}}groupmode": "layer", f"{{{INK}}}label": "Figure"})
layers = {}
for fg in [c for c in root if c.tag == q("g")]:
    items = []; flatten(fg, items); root.remove(fg)
    for n, it in enumerate(items):
        if it.tag == q("defs"): root.append(it); continue
        k = kind(it); layers[k] = layers.get(k, 0) + 1
        if it.get("id") == "patch_1" and len(bg) == 0: bg.append(it); it.set(f"{{{INK}}}label", "Page background"); continue
        label = k.rstrip("s").replace("Image (3D render)", "3D render")
        if k == "Text":
            words = " ".join(x.strip() for x in it.itertext() if x.strip())[:40]
            label = f"Text: {words}"
        it.set(f"{{{INK}}}label", label); main.append(it)
root.append(bg); root.append(main)
nv = ET.Element(f"{{{SOD}}}namedview", {"id": "namedview1", f"{{{INK}}}document-units": "mm", "pagecolor": "#ffffff"})
root.insert(0, nv)
tree.write(outbase + ".svg", xml_declaration=True, encoding="utf-8")
print(f"[finish] {src}: respaced {n_resp} labels, {n_merge} maths runs, objects {layers}")
for ext, extra in (("pdf", ["--export-pdf-version=1.5"]), ("png", ["--export-dpi=600", "--export-background=white", "--export-background-opacity=1"])):
    subprocess.run(["inkscape", outbase + ".svg", f"--export-type={ext}", f"--export-filename={outbase}.{ext}", *extra],
                   check=True, stderr=subprocess.DEVNULL)
print("[export] Inkscape", outbase + ".pdf/.png")
