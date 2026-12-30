"""per-modality opinions for the Arm20 TMC-rule checkpoints (inference only; same logic as kits/s1_infer.py).
usage: py s0_infer_a20.py arm20c|arm20e     (env VAL=1 -> validation animal)
Reads kits/fusion (checkpoints, data); writes redundancy/opinions[_val]/<ds>__<kit>__tmc__f<f>_s<s>.npz.
"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, glob, json, time
ds = sys.argv[1]; os.environ["DS"] = ds
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
import numpy as np, torch
torch.set_num_threads(4)
from paths import ROOT
from model import ReliaFuse, MODS, KEEP, RUNS_DIR, SUB
VAL = os.environ.get("VAL") == "1"
OUT = RELIA_ROOT + r"\redundancy\opinions_val" if VAL else RELIA_ROOT + r"\redundancy\opinions"
os.makedirs(OUT, exist_ok=True)
W = dict(np.load(os.path.join(ROOT, "data", SUB, "windows.npz"))); T = {k: torch.from_numpy(v) for k, v in W.items()}; cow = W["cow"]
runs = [r for r in sorted(glob.glob(os.path.join(ROOT, RUNS_DIR, "tmc_lf1.0_f*_s*"))) if os.path.exists(os.path.join(r, "model.pt"))]
for r in runs:
    j = json.load(open(os.path.join(r, "summary.json"))); f, s = j["fold"], j["seed"]
    of = os.path.join(OUT, f"{ds}__{'-'.join(KEEP)}__tmc__f{f}_s{s}.npz")
    net = ReliaFuse(variant="tmc"); mk = net.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location="cpu"), strict=False)
    assert set(mk.missing_keys) <= {"beta"} and not mk.unexpected_keys, mk
    net.eval()
    te = np.where(cow == ((f + 1) % (int(cow.max()) + 1) if VAL else f))[0]
    A, AB, P = [], [], []
    with torch.no_grad():
        for b in range(0, len(te), 512):
            o = net({k: v[te[b:b + 512]] for k, v in T.items()})
            A.append(o["alpha_m"].numpy()); AB.append(o["absent"].numpy()); P.append((o["alpha"] / o["alpha"].sum(-1, keepdim=True)).numpy())
    A, AB, P = np.concatenate(A), np.concatenate(AB), np.concatenate(P)
    ps = P if VAL else np.load(os.path.join(r, "test_clean.npz"))["p"]
    np.savez_compressed(of, alpha_m=A.astype(np.float32), absent=AB, y=W["y"][te], p_saved=ps, p_now=P, fold=f, seed=s, mods=np.array(KEEP), test_f1=j["test_f1"])
    print(os.path.basename(of), len(te), "max|dp|", round(float(np.abs(ps - P).max()), 6), flush=True)
