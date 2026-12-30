"""Step 1: re-run inference from saved TMC checkpoints and save per-modality opinions (CPU, no training).

usage: py s1_infer.py <DS> <KEEP or 'full'> <variant> [seeds]
Writes <RELIA_ROOT>\\kits\\opinions\\<ds>__<kit>__<variant>__f<fold>_s<seed>.npz with alpha_m (N,M,K), absent (N,M), y, p_saved.
Existing results and code under IF_fusion are only read.
"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, glob, json, time
ds, keep, variant = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ["DS"] = ds
if keep != "full":
    os.environ["KEEP"] = keep
SRC = RELIA_ROOT + r"\IF_fusion\src"
sys.path.insert(0, SRC)
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("NTH", "8")))
from paths import ROOT
from model import ReliaFuse, MODS, KEEP, RUNS_DIR, SUB, K

VAL = os.environ.get("VAL") == "1"  # 1: opinions on the validation cow (next group), used only to estimate the heads' own marginal
OUT = RELIA_ROOT + r"\kits\opinions_val" if VAL else RELIA_ROOT + r"\kits\opinions"
kt = "" if KEEP == MODS else "_K" + "-".join(KEEP)
WPATH = os.path.join(ROOT, "data", SUB, "windows.npz") if SUB else os.path.join(ROOT, "data", "windows", "labelled_s10.npz")
W = dict(np.load(WPATH))
T = {k: torch.from_numpy(v) for k, v in W.items()}
cow = W["cow"]
runs = sorted(glob.glob(os.path.join(ROOT, RUNS_DIR, f"{variant}{kt}_lf1.0_f*_s*")))
runs = [r for r in runs if "_smoke" not in r and os.path.exists(os.path.join(r, "model.pt"))]
kitname = "-".join(KEEP)
for r in runs:
    j = json.load(open(os.path.join(r, "summary.json")))
    f, s = j["fold"], j["seed"]
    of = os.path.join(OUT, f"{ds}__{kitname}__{variant}__f{f}_s{s}.npz")
    if os.path.exists(of):
        continue
    t0 = time.time()
    net = ReliaFuse(variant=variant)
    mk = net.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location="cpu"), strict=False)
    # older checkpoints lack parameters added later that the TMC operator never uses (e.g. 'beta'); anything else is an error
    assert set(mk.missing_keys) <= {"beta"} and not mk.unexpected_keys, mk
    net.eval()
    te = np.where(cow == ((f + 1) % (int(cow.max()) + 1) if VAL else f))[0]
    A, AB, P = [], [], []
    with torch.no_grad():
        for b in range(0, len(te), 512):
            B = {k: v[te[b:b + 512]] for k, v in T.items()}
            o = net(B)
            A.append(o["alpha_m"].numpy()); AB.append(o["absent"].numpy())
            P.append((o["alpha"] / o["alpha"].sum(-1, keepdim=True)).numpy())
    A, AB, P = np.concatenate(A), np.concatenate(AB), np.concatenate(P)
    ps = P if VAL else np.load(os.path.join(r, "test_clean.npz"))["p"]
    dev = float(np.abs(ps - P).max())
    np.savez_compressed(of, alpha_m=A.astype(np.float32), absent=AB, y=W["y"][te], p_saved=ps, p_now=P, fold=f, seed=s,
                        mods=np.array(KEEP), test_f1=j["test_f1"])
    print(os.path.basename(of), "N", len(te), "max|p_saved-p_now|", round(dev, 6), round(time.time() - t0, 1), "s", flush=True)

