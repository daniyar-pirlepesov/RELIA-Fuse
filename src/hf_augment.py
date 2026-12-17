"""Window-level training augmentation for any dataset defined in model.py (used for MHEALTH):
bursts (M2), rate degradation (M4) and modality removal (M5), as in p2_augment. Silent faults are never used."""
import numpy as np, torch
from model import HF, LF

RATE_K = [1, 2, 5, 10, 20, 50]


def augment(B, p_none=0.3, gen=None):
    HFM, ALL = list(HF), list(HF) + list(LF)
    N = B[HFM[0]].shape[0]; dev = B[HFM[0]].device
    g = gen or np.random
    s = torch.tensor(g.choice(4, N, p=[p_none] + [(1 - p_none) / 3] * 3), device=dev)  # 0 none, 1 M2, 2 M4, 3 M5
    sev = torch.tensor(g.choice([0.1, 0.3, 0.5, 0.7, 0.9], N), device=dev, dtype=torch.float32)
    rnd = lambda *sh: torch.rand(*sh, device=dev)
    for m in ALL:  # M5
        B[m + "_m"] = B[m + "_m"] * (~((s == 3) & (rnd(N) < sev)))[:, None].float()
    for m in ALL:  # M2
        sel = (s == 1) & (rnd(N) < 0.7)
        v = B[m + "_m"]; T = v.shape[1]
        if m in HF:
            L = (sev * T * (0.5 + rnd(N))).clamp(max=T).long()
            st = (rnd(N) * (T - L + 1).float()).long()
            ar = torch.arange(T, device=dev)[None]
            span = (ar >= st[:, None]) & (ar < (st + L)[:, None])
            B[m + "_m"] = v * (~(span & sel[:, None])).float()
        else:
            B[m + "_m"] = v * (~((rnd(N, T) < sev[:, None]) & sel[:, None])).float()
    sel = s == 2  # M4
    kidx = torch.tensor(RATE_K, device=dev)[(sev * 5 / 0.9 + 0.5).long().clamp(1, 5)]
    T = B[HFM[0]].shape[1]
    keep = (torch.arange(T, device=dev)[None] % kidx[:, None]) == 0
    for m in HFM:
        B[m + "_m"] = B[m + "_m"] * (keep | ~sel[:, None]).float()
    return B
