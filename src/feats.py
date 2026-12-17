"""Hand-crafted window features for the resample-and-concatenate baselines.
Missing values stay NaN (HistGradientBoosting handles them natively)."""
import numpy as np


def _stats(x, m):
    # x (N,T,C), m (N,T) -> mean,std,min,max,energy of 1st diff per channel; NaN if no valid samples
    m3 = m[..., None] > 0
    n = m3.sum(1)
    xm = np.where(m3, x, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        mu = np.nanmean(xm, 1); sd = np.nanstd(xm, 1)
        mn = np.nanmin(xm, 1); mx = np.nanmax(xm, 1)
        d = np.diff(xm, axis=1)
        de = np.nanmean(np.abs(d), 1)
    out = np.concatenate([mu, sd, mn, mx, de], 1)
    out[(n[:, 0] == 0)] = np.nan
    return out


def _last(x, m, age):
    # last valid token values + its age; NaN if none
    N, K, C = x.shape
    has = m.sum(1) > 0
    li = K - 1 - np.argmax(m[:, ::-1] > 0, 1)
    v = x[np.arange(N), li]
    a = age[np.arange(N), li][:, None]
    out = np.concatenate([v, a], 1).astype(np.float32)
    out[~has] = np.nan
    return out


def _uwb_motion(W):
    x, m, age = W["uwb"][..., :3], W["uwb_m"], W["uwb_age"]
    xm = np.where(m[..., None] > 0, x, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        sd = np.nanstd(xm, 1)
        step = np.nanmean(np.linalg.norm(np.diff(xm, axis=1), axis=2), 1)[:, None]
    return np.concatenate([sd, step, m.sum(1, keepdims=True)], 1)


def window_features(W):
    f = [_stats(W["imu"], W["imu_m"]), _stats(W["head"], W["head_m"]), _stats(W["baro"], W["baro_m"]),
         np.where(W["baro_m"].sum(1) > 0, W["baro_lvl"], np.nan)[:, None],
         _last(W["uwb"], W["uwb_m"], W["uwb_age"]), _uwb_motion(W),
         _last(W["ntemp"], W["ntemp_m"], W["ntemp_age"]),
         _last(W["ankle"], W["ankle_m"], W["ankle_age"]),
         _last(W["cbt"], W["cbt_m"], W["cbt_age"]), _last(W["thi"], W["thi_m"], W["thi_age"])]
    return np.concatenate(f, 1).astype(np.float32)
