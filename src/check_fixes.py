"""Unit checks for the code repairs made after v1.0-submitted (synthetic inputs + 64 real windows; CPU only).

  [1] silent stuck fault keeps validity masks       [2] Grid-TF ever-observed flag
  [3] BRITS reverse pass uses time to next obs       [4] GRU-D input decay receives gradient
  [6] Gain@90 keeps the full class set
Optional: set LEGACY_SRC to the src/ folder of v1.0-submitted to print the old behaviour of check [1] next to the new.
usage: python check_fixes.py   -> prints the result per check and writes results/check_fixes.txt
"""
import os, sys, importlib.util
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# --------------------------------------------------------------------------- 1. silent stuck fault keeps masks
class ForcedRNG:
    """random() -> 0 (always fault), integers(3) -> 0 (stuck), integers(n) -> donor row."""
    def __init__(self, donor): self.donor = donor; self.calls = 0
    def random(self, *a): return 0.0
    def integers(self, n, *a):
        self.calls += 1
        return 0 if n == 3 else self.donor
    def normal(self, *a, **k): raise RuntimeError
    def choice(self, *a): return 1


def silent_counts(Missingness, donor):
    hf = np.zeros((5, 12), np.float32); hf[:, :] = np.arange(5)[:, None]
    hf[3, :] = np.nan  # one missing row
    uwb = np.zeros((0, 8)); nt = np.zeros((0, 2)); mn = np.zeros((0, 6))
    M = Missingness("M6", 1.0, 0)
    M._silent(hf, uwb, nt, mn, ForcedRNG(donor))
    return int(np.isfinite(hf[:, 0:6]).all(1).sum())


sys.path.insert(0, HERE)
os.chdir(HERE)
new = load_module(os.path.join(HERE, "data.py"), "data_new")
old = load_module(os.path.join(os.environ["LEGACY_SRC"], "data.py"), "data_old") if os.environ.get("LEGACY_SRC") else None
for donor in (0, 3):
    n = silent_counts(new.Missingness, donor)
    o = f"{silent_counts(old.Missingness, donor)}" if old else "n/a"
    say(f"[1] stuck fault, 4 valid + 1 missing IMU rows, donor row {donor} ({'valid' if donor != 3 else 'missing'}): "
        f"valid rows before fix = {o}, after fix = {n}  -> {'PASS' if n == 4 else 'FAIL'}")

# --------------------------------------------------------------------------- 2-4. grid baselines
import baselines as BL
from model import MODS, CTX_S
from data import WINDOWS
Z = np.load(WINDOWS)
idx = np.arange(64)
B = {k: torch.from_numpy(np.asarray(Z[k][idx])) for k in Z.files if k not in ("cow", "end", "y")}
Bmiss = {k: (torch.zeros_like(v) if k.endswith("_m") else v) for k, v in B.items()}
X, Mk, D, ab, E = BL.to_grid(Bmiss, with_ever=True)
seen_old = (D < 599).float()
say(f"[2] Grid-TF, fully missing input: old seen flag mean = {seen_old.mean():.3f} (should be 0), "
    f"ever-observed flag mean = {E.mean():.3f}; absent all = {bool(ab.all())} -> {'PASS' if E.sum() == 0 and ab.all() else 'FAIL'}")
torch.manual_seed(0)
g = BL.GridTF().eval()
with torch.no_grad():
    o = g(Bmiss)
say(f"[2] Grid-TF forward on fully missing input finite: {bool(torch.isfinite(o['logits']).all())}")
_, _, D1, _, E1 = BL.to_grid(B, with_ever=True)
say(f"[2] real windows: ever-observed fraction per stream {dict(zip(MODS, E1.mean((0, 1)).numpy().round(3)))}")

# asymmetric gap: one observation at step 2 of G
G = BL.G
Mk_ = torch.zeros(1, G, len(MODS)); Mk_[0, 2, :] = 1
Df = torch.zeros(1, G, len(MODS)); d = torch.tensor([float(CTX_S[m]) for m in MODS])
for t in range(G):
    d = torch.where(Mk_[0, t] > 0, torch.zeros_like(d), d + BL.DT); Df[0, t] = d
Db = BL.backward_gaps(Mk_, Df)
fwd_t0 = float(Df[0, 0, 0]); bwd_t0 = float(Db[0, G - 1, 0])  # reversed index G-1 = forward step 0
say(f"[3] BRITS asymmetric gap (obs at step 2, DT={BL.DT}s): forward step 0 time-since-last = {fwd_t0:.1f}s, "
    f"time-to-next (reverse pass) = {bwd_t0:.1f}s, old flipped value = {float(Df.flip(1)[0, G - 1, 0]):.1f}s "
    f"-> {'PASS' if abs(bwd_t0 - 2 * BL.DT) < 1e-6 else 'FAIL'}")

# GRU-D: gradient reaches the input decay
for label, init in (("old zero init", True), ("new init", False)):
    torch.manual_seed(0)
    net = BL.GRUD()
    if init:
        with torch.no_grad(): net.gx.zero_(); net.bx.zero_()
    out = net(B); out["logits"].sum().backward()
    say(f"[4] GRU-D {label}: |grad gx| = {net.gx.grad.abs().sum():.3e}, |grad bx| = {net.bx.grad.abs().sum():.3e}")

# --------------------------------------------------------------------------- 6. risk-coverage keeps the class set
from metrics import risk_coverage
y = np.array([0] * 9 + [1]); prob = np.zeros((10, 2)); prob[:, 0] = 0.9; prob[:, 1] = 0.1
prob[9] = [0.55, 0.45]  # the rare positive is the least confident window and is predicted wrong
prob[0] = [0.4, 0.6]     # one confident false positive
rc_old = risk_coverage(prob, y, fixed_labels=False)[0.9]; rc_new = risk_coverage(prob, y)[0.9]
say(f"[6] Gain@90 class set: full-coverage macro-F1 = {risk_coverage(prob, y)[1.0]:.3f}; at 90% subset rule = {rc_old:.3f}, "
    f"full class set = {rc_new:.3f}")
os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
open(os.path.join(HERE, "..", "results", "check_fixes.txt"), "w").write("\n".join(OUT) + "\n")
