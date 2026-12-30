"""Model cost: parameters and CPU inference latency (batch 1, median of 200 runs) and throughput (batch 256).
Writes results/cost.csv (or results_p2/cost.csv with DS=pamap2)."""
import os, time
import numpy as np, pandas as pd, torch
from paths import ROOT
from model import DS
from baselines import make

torch.set_num_threads(4)
P2 = DS == "pamap2"
W = np.load(os.path.join(ROOT, "data", "p2", "windows.npz") if P2 else os.path.join(ROOT, "data", "windows", "labelled_s10.npz"), mmap_mode="r")
keys = [k for k in W.files if k not in ("cow", "end", "y")]
B1 = {k: torch.from_numpy(np.array(W[k][:1])) for k in keys}
B256 = {k: torch.from_numpy(np.array(W[k][:256])) for k in keys}
rows = []
for v in ["relia3", "relia2", "equal", "concat", "tmc", "late", "grid_tf", "grud", "brits"]:
    net = make(v).eval()
    npar = sum(p.numel() for p in net.parameters())
    with torch.no_grad():
        for _ in range(10): net(B1)
        t = []
        for _ in range(200):
            s = time.perf_counter(); net(B1); t.append(time.perf_counter() - s)
        s = time.perf_counter(); net(B256); thr = 256 / (time.perf_counter() - s)
    rows.append(dict(model=v, params=npar, cpu_ms_b1=1000 * np.median(t), cpu_windows_per_s=thr))
    print(rows[-1], flush=True)
od = os.path.join(ROOT, "results_p2" if P2 else "results"); os.makedirs(od, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(od, "cost.csv"), index=False)

