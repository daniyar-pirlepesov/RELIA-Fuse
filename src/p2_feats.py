"""Hand-crafted window features for the PAMAP2 GBM baseline (NaN where a stream is missing; HistGBM handles NaN)."""
import numpy as np

HFM = ["hand", "chest", "ankle"]


def p2_features(W):
    F = []
    for m in HFM:
        x, v = W[m].astype(np.float32), W[m + "_m"] > 0
        xm = np.where(v[..., None], x, np.nan)
        with np.errstate(all="ignore"):
            F += [np.nanmean(xm, 1), np.nanstd(xm, 1), np.nanmin(xm, 1), np.nanmax(xm, 1),
                  np.nanpercentile(xm, 25, 1), np.nanpercentile(xm, 75, 1)]
            acc = np.linalg.norm(xm[..., :3], axis=-1)
            F += [np.nanmean(acc, 1, keepdims=True), np.nanstd(acc, 1, keepdims=True)]
    for m, c in [("hr", 1), ("temp", 3)]:
        x, v = W[m].astype(np.float32), W[m + "_m"] > 0
        xm = np.where(v[..., None], x, np.nan)
        T = x.shape[1]
        li = T - 1 - np.argmax(v[:, ::-1], 1)
        last = x[np.arange(len(x)), li]
        last[~v.any(1)] = np.nan
        with np.errstate(all="ignore"):
            F += [last, np.nanmean(xm, 1), np.nanstd(xm, 1)]
    return np.concatenate(F, 1).astype(np.float32)
