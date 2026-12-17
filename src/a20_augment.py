"""v7: training augmentation for the Arm20 feature-token datasets (one token per sensor).
Only the sensor-removal part (M5) of hf_augment is meaningful here: with probability 0.7 a window is augmented and each sensor is
removed with probability sev ~ U{0.1,...,0.9} (bursts and rate degradation have no meaning for a single token)."""
import numpy as np, torch
from model import LF


def augment(B, p_none=0.3, gen=None):
    ALL = list(LF)
    N = B[ALL[0]].shape[0]; dev = B[ALL[0]].device
    g = gen or np.random
    s = torch.tensor(g.random(N) >= p_none, device=dev)
    sev = torch.tensor(g.choice([0.1, 0.3, 0.5, 0.7, 0.9], N), device=dev, dtype=torch.float32)
    for m in ALL:
        drop = s & (torch.rand(N, device=dev) < sev)
        B[m + "_m"] = B[m + "_m"] * (~drop)[:, None].float()
    return B
