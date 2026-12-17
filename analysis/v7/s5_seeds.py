"""v7 step 5: seeds 1 and 2 for TMC rule and Equal-Att on the 9 UFRO-Collar kits (then LAvg if time allows).
Uses an unmodified copy of the code in v7\\fusion\\src, so runs are written to v7\\fusion\\runs_uf (originals untouched).
Order: full kit, then the 4 kits whose gap CI covers zero most widely, then the rest."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, v7/, v8/, v9/, v10/
import os, subprocess, sys, time
SRC = RELIA_ROOT + r"\v7\fusion\src"
KITS = ["full", "macc,mgyr,mmag", "macc,mgyr", "bacc,bgyr", "bgyr,mgyr", "bacc,mmag", "bacc,macc", "bacc,bori", "bori,mmag"]
spec = sys.argv[1] if len(sys.argv) > 1 else "tmc,equal:0-9:s1:e20;tmc,equal:0-9:s2:e20"
t0 = time.time()
for k in KITS:
    env = dict(os.environ, DS="ufro")
    env.pop("KEEP", None)
    if k != "full":
        env["KEEP"] = k
    print(time.strftime("%H:%M:%S"), "kit", k, flush=True)
    subprocess.run([sys.executable, "-u", "runq.py", spec], cwd=SRC, env=env)
    print("elapsed h", round((time.time() - t0) / 3600, 2), flush=True)
