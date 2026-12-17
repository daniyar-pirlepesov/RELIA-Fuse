"""Step 4(c): cost of one operator on MmCows (full kit), CPU. Run in its own process so peak RAM is per model.
usage: py s4_cost_model.py <variant>  -> prints one JSON line"""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys, time, json, ctypes, ctypes.wintypes as wt
os.environ["DS"] = "mmcows"
sys.path.insert(0, RELIA_ROOT + r"\IF_fusion\src")
import numpy as np, torch
from torch.utils.flop_counter import FlopCounterMode
from baselines import make

v = sys.argv[1]


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def mem():
    import psutil
    m = psutil.Process().memory_info()
    return m.wset, m.peak_wset


# 64 MmCows windows saved once by the caller (logs/cost_batch64.pt), so the peak RAM reflects python + torch + model only
B64 = torch.load(RELIA_ROOT + r"\kits\logs\cost_batch64.pt")
B1 = {k: v[:1].clone() for k, v in B64.items()}
input_bytes = sum(t.numel() * t.element_size() for t in B1.values())
torch.manual_seed(0)
_, peak_base = mem()  # python + torch + one batch, before the model exists
net = make(v)
# parameters actually used by this operator's forward pass (the shared class also holds unused heads)
net.train(False)
out = net(B64)
key = "logits" if "logits" in out else "alpha"
out[key].float().sum().backward()
used = sum(p.numel() for p in net.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
total = sum(p.numel() for p in net.parameters())
net.zero_grad(set_to_none=True)
fc = FlopCounterMode(display=False)
with fc:
    net(B1)
flops = fc.get_total_flops()
net.zero_grad(set_to_none=True)
res = dict(model=v, params_total=total, params_used=used, flops_per_window=flops, input_bytes_per_window=input_bytes)
ws0, _ = mem()
for nth in (1, 4):
    torch.set_num_threads(nth)
    with torch.no_grad():
        for _ in range(20):
            net(B1)
        t = []
        for _ in range(300):
            s = time.perf_counter(); net(B1); t.append(time.perf_counter() - s)
    res[f"ms_b1_{nth}thr_median"] = 1000 * float(np.median(t))
    res[f"ms_b1_{nth}thr_p95"] = 1000 * float(np.percentile(t, 95))
ws1, peak = mem()
res["peak_working_set_MB"] = peak / 2 ** 20
res["peak_base_MB"] = peak_base / 2 ** 20
res["working_set_after_MB"] = ws1 / 2 ** 20
res["model_fp32_MB"] = used * 4 / 2 ** 20
print(json.dumps(res))


