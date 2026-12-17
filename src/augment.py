"""Window-level versions of the missingness scenarios M1-M5, used as training
augmentation (manuscript 3.7). Evaluation uses the day-level protocol in data.Missingness."""
import numpy as np, torch
from data import load_norm

_st = load_norm()
FEED_Y = float((-600 - _st["uwb"][0][1]) / _st["uwb"][1][1])  # normalised UWB y of the feed-bunk line
HFM = ["imu", "head", "baro"]
ALL = ["imu", "head", "baro", "uwb", "ntemp", "ankle", "cbt", "thi"]
RATE_K = [1, 2, 5, 10, 20, 50]


def augment(B, p_none=0.3, gen=None):
    """In-place masking of the *_m validity masks of a batch on any device."""
    N = B["imu"].shape[0]
    dev = B["imu"].device
    g = gen or np.random
    sc = g.choice(6, N, p=[p_none] + [(1 - p_none) / 5] * 5)  # 0 none, 1..5 = M1..M5
    sev = torch.tensor(g.choice([0.1, 0.3, 0.5, 0.7, 0.9], N), device=dev, dtype=torch.float32)
    rnd = lambda *s: torch.rand(*s, device=dev)

    def drop(m, which):
        B[m + "_m"] = B[m + "_m"] * (~which)[:, None].float()

    s = torch.tensor(sc, device=dev)
    # M1: cheaper-kit modalities absent per animal
    for m in ["ankle", "cbt", "ntemp", "baro"]:
        drop(m, (s == 1) & (rnd(N) < sev))
    # M5: any modality absent (keep at least imu or uwb half the time)
    for m in ALL:
        drop(m, (s == 5) & (rnd(N) < sev))
    # M2: bursts. hf: a contiguous span covering ~sev of the window; low-rate: tokens dropped w.p. sev
    for m in ALL:
        sel = (s == 2) & (rnd(N) < 0.7)
        v = B[m + "_m"]
        T = v.shape[1]
        if m in HFM:
            L = (sev * T * (0.5 + rnd(N))).clamp(max=T).long()
            st = (rnd(N) * (T - L + 1).float()).long()
            ar = torch.arange(T, device=dev)[None]
            span = (ar >= st[:, None]) & (ar < (st + L)[:, None])
            B[m + "_m"] = v * (~(span & sel[:, None])).float()
        else:
            B[m + "_m"] = v * (~((rnd(N, T) < sev[:, None]) & sel[:, None])).float()
    # M3: UWB dropped in the feed zone w.p. sev, elsewhere sev/4; in-zone noise
    sel = s == 3
    inz = B["uwb"][..., 1] < FEED_Y
    pd_ = torch.where(inz, sev[:, None], sev[:, None] / 4)
    B["uwb_m"] = B["uwb_m"] * (~((rnd(*inz.shape) < pd_) & sel[:, None])).float()
    noise = torch.randn_like(B["uwb"][..., :3]) * (sev[:, None, None] * 100 / float(_st["uwb"][1][0]))
    B["uwb"] = B["uwb"].clone()
    B["uwb"][..., :3] += noise * (inz & sel[:, None])[..., None].float()
    # M4: rate degradation of 10 Hz streams
    sel = s == 4
    kidx = torch.tensor(RATE_K, device=dev)[(sev * 5 / 0.9 + 0.5).long().clamp(1, 5)]  # 0.1->2 ... 0.9->50
    ar = torch.arange(100, device=dev)[None]
    keep = (ar % kidx[:, None]) == 0
    for m in HFM:
        B[m + "_m"] = B[m + "_m"] * (keep | ~sel[:, None]).float()
    return B
