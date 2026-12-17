"""Dataset-agnostic window features (for any DS in model.py): used by the MHEALTH GBM baseline and by the
redundancy index. NaN where a stream is missing (HistGBM handles NaN)."""
import numpy as np
from model import HF, LF


def gen_features(W, mods=None):
    mods = mods or (list(HF) + list(LF))
    F = []
    for m in mods:
        x, v = W[m].astype(np.float32), W[m + "_m"] > 0
        xm = np.where(v[..., None], x, np.nan)
        with np.errstate(all="ignore"):
            if m in HF:
                F += [np.nanmean(xm, 1), np.nanstd(xm, 1), np.nanmin(xm, 1), np.nanmax(xm, 1),
                      np.nanpercentile(xm, 25, 1), np.nanpercentile(xm, 75, 1)]
                if x.shape[-1] >= 3:
                    mag = np.linalg.norm(xm[..., :3], axis=-1)
                    F += [np.nanmean(mag, 1, keepdims=True), np.nanstd(mag, 1, keepdims=True)]
            else:
                T = x.shape[1]
                li = T - 1 - np.argmax(v[:, ::-1], 1)
                last = x[np.arange(len(x)), li].copy()
                last[~v.any(1)] = np.nan
                F += [last, np.nanmean(xm, 1), np.nanstd(xm, 1)]
    return np.concatenate(F, 1).astype(np.float32)
