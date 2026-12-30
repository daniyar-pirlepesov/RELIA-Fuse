"""Nested selection, step 2 (GPU): inner training runs. For each outer cow u and each of its 3 inner folds, train
the candidate operators on the 7 inner-training cows with the outer-cow-free normalisation (data/nested/win_u{u}/),
early-stop on the inner validation cow, score on the inner test cow. The outer cow is never used.
usage: python nested_train.py [ops=equal,concat,tmc] [epochs=20]
"""
import os, sys, json, subprocess
import pandas as pd
from paths import ROOT

OPS = (sys.argv[1] if len(sys.argv) > 1 else "equal,concat,tmc").split(",")
EP = sys.argv[2] if len(sys.argv) > 2 else "20"
F = pd.read_csv(os.path.join(ROOT, "results", "nested_folds.csv"))
RD = os.path.join(ROOT, "runs_nested"); LD = os.path.join(ROOT, "logs", "nested")
os.makedirs(RD, exist_ok=True); os.makedirs(LD, exist_ok=True)
for _, r in F.iterrows():
    for op in OPS:
        name = f"u{r.outer}_t{r.inner_test}_{op}"
        od = os.path.join(RD, name)
        if os.path.exists(os.path.join(od, "summary.json")):
            continue
        tr = [int(c) for c in str(r.inner_train).split(",")]
        assert r.outer not in tr and r.outer not in (r.inner_val, r.inner_test)
        cmd = [sys.executable, "train.py", "--variant", op, "--fold", str(r.inner_test), "--seed", "0", "--epochs", EP,
               "--windows", os.path.join(ROOT, "data", "nested", f"win_u{r.outer}"), "--train_cows", r.inner_train,
               "--val_cow", str(r.inner_val), "--test_cow", str(r.inner_test), "--out", od]
        with open(os.path.join(LD, name + ".log"), "w") as lg:
            subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.abspath(__file__)))
        try:
            s = json.load(open(os.path.join(od, "summary.json")))
            print(name, round(s["test_f1"], 4), s["seconds"], "s", flush=True)
        except Exception:
            print(name, "FAILED", flush=True)
