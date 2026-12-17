"""Step 8(c), network part: TMC rule and Equal-Att on the MmCows full kit with only N = 4 or 6 training cows per fold
(1 seed, 20 epochs, cow draw subseed 0, same draw as s8c_syn.py). Waits until step 5 has finished so the GPU is not shared.
Runs go to IF_fusion/runs_sub."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, subprocess, sys, time, json
SRC = RELIA_ROOT + r"\IF_fusion\src"
LAST5 = RELIA_ROOT + r"\IF_fusion\runs_uf\equal_Kbori-mmag_lf1.0_f9_s2\summary.json"
while not os.path.exists(LAST5):
    time.sleep(60)
env = dict(os.environ, DS="mmcows"); env.pop("KEEP", None)
logd = RELIA_ROOT + r"\IF_fusion\logs"
for N in (4, 6):
    for f in range(10):
        for v in ("tmc", "equal"):
            name = f"{v}_n{N}_lf1.0_f{f}_s0"
            if os.path.exists(os.path.join(RELIA_ROOT + r"\IF_fusion\runs_sub", name, "summary.json")):
                continue
            t0 = time.time()
            with open(os.path.join(logd, "sub_" + name + ".log"), "w") as lg:
                subprocess.run([sys.executable, "train_sub.py", "--variant", v, "--fold", str(f), "--seed", "0", "--epochs", "20",
                                "--ntrain", str(N), "--subseed", "0"], stdout=lg, stderr=subprocess.STDOUT, cwd=SRC, env=env)
            try:
                print(time.strftime("%H:%M"), name, json.load(open(os.path.join(RELIA_ROOT + r"\IF_fusion\runs_sub", name, "summary.json")))["test_f1"],
                      round(time.time() - t0), "s", flush=True)
            except Exception:
                print(name, "FAILED", flush=True)
