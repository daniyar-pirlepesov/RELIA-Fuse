"""Run a list of train.py jobs one after another (single GPU); skips finished runs."""
import os, subprocess, sys, json
from paths import ROOT
from model import RUNS_DIR, KEEP, MODS
KT = "" if KEEP == MODS else "_K" + "-".join(KEEP)

jobs = []
spec = sys.argv[1]  # e.g. "relia,equal,concat:0-9:s0:e20"
for part in spec.split(";"):
    vs, folds, seed, ep = part.split(":")
    f0, f1 = map(int, folds.split("-"))
    for f in range(f0, f1 + 1):
        for v in vs.split(","):
            jobs.append((v, f, int(seed[1:]), int(ep[1:])))
extra = sys.argv[2:]
logd = os.path.join(ROOT, "logs"); os.makedirs(logd, exist_ok=True)
for v, f, s, e in jobs:
    tag = next((extra[i + 1] for i, x in enumerate(extra) if x == "--tag"), "")
    lf = next((extra[i + 1] for i, x in enumerate(extra) if x == "--label_frac"), "1.0")
    name = f"{v}{tag}{KT}_lf{float(lf)}_f{f}_s{s}"
    if os.path.exists(os.path.join(ROOT, RUNS_DIR, name, "summary.json")):
        continue
    with open(os.path.join(logd, name + ".log"), "w") as lg:
        r = subprocess.run([sys.executable, "train.py", "--variant", v, "--fold", str(f), "--seed", str(s), "--epochs", str(e)] + extra,
                           stdout=lg, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.abspath(__file__)))
    try:
        print(name, json.load(open(os.path.join(ROOT, RUNS_DIR, name, "summary.json")))["test_f1"], flush=True)
    except Exception:
        print(name, "FAILED rc", r.returncode, flush=True)

