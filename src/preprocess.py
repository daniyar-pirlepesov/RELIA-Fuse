"""Stage 1: convert raw MmCows CSVs into native-rate per-cow-day arrays.

Reads only from the raw data folder; writes only under IF_fusion/data/cache.
Output per cow-day (cow C01..C10 wears tag T01..T10, verified via UWB vs
visual location on 07-25):
  hf.npy      float32 (864000, 12)  10 Hz grid from local midnight, NaN = missing
              [ax, ay, az, mx, my, mz, roll, pitch, yaw, accel_norm, rel_angle, pressure_Pa]
  uwb.npy     float64 (n, 8)  native ~15 s: [t, x, y, z, n_anchors, mean_LOS, mean_RSSI, min_dist]
  ntemp.npy   float64 (n, 2)  native ~15 s: [t, neck_device_temp_C]
  minute.npy  float32 (1440, 6) 60 s grid: [lying, ank_ax, ank_ay, ank_az, cbt_C, thi]
  labels.npy  int8 (86400,)   only for 0725, 1 Hz behaviour id (0 = unknown)
Times t are seconds since local (America/Chicago) midnight.
Also writes data/cache/missingness.csv with per cow-day NaN fractions.
"""
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

RAW = os.environ.get("MMCOWS_RAW", os.path.join("MmCows", "sensor_data"))  # folder of the MmCows sensor_data download
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")
COWS = [f"C{i:02d}" for i in range(1, 11)]
DAYS = ["0721", "0722", "0723", "0724", "0725", "0726", "0727", "0728",
        "0729", "0730", "0731", "0801", "0802", "0803", "0804"]
HF_COLS = ["ax", "ay", "az", "mx", "my", "mz", "roll", "pitch", "yaw",
           "accel_norm", "rel_angle", "pressure"]
TZ = "America/Chicago"


def day0(d):
    return pd.Timestamp(f"2023-{d[:2]}-{d[2:]}", tz=TZ).timestamp()


def to_grid(ts, vals, t0, n, dt):
    out = np.full((n, vals.shape[1]), np.nan, np.float32)
    idx = np.rint((ts - t0) / dt).astype(np.int64)
    ok = (idx >= 0) & (idx < n)
    out[idx[ok]] = vals[ok]
    return out


def read_day_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def per_cow_long(path, t0, cols):
    df = pd.read_csv(path)
    df = df[(df.timestamp >= t0) & (df.timestamp < t0 + 86400)]
    return df.timestamp.to_numpy(np.float64), df[cols].to_numpy(np.float32)


def job(args):
    cow, d = args
    tag = "T" + cow[1:]
    t0 = day0(d)
    od = os.path.join(OUT, f"{cow}_{d}")
    os.makedirs(od, exist_ok=True)
    stats = dict(cow=cow, day=d)

    # ---- 10 Hz streams
    hf = np.full((864000, 12), np.nan, np.float32)
    im = read_day_csv(rf"{RAW}\main_data\immu\{tag}\{tag}_{d}.csv")
    if im is not None:
        hf[:, 0:6] = to_grid(im.timestamp.to_numpy(), im.iloc[:, 1:7].to_numpy(np.float32), t0, 864000, 0.1)
    hd = read_day_csv(rf"{RAW}\sub_data\head_direction\{tag}\{tag}_{d}.csv")
    if hd is not None:
        hf[:, 6:11] = to_grid(hd.timestamp.to_numpy(), hd[["roll", "pitch", "yaw", "accel_norm", "relative_angle"]].to_numpy(np.float32), t0, 864000, 0.1)
    pr = read_day_csv(rf"{RAW}\main_data\pressure\{tag}\{tag}_{d}.csv")
    if pr is not None:
        hf[:, 11:12] = to_grid(pr.timestamp.to_numpy(), pr[["pressure_Pa"]].to_numpy(np.float32), t0, 864000, 0.1)
    np.save(os.path.join(od, "hf.npy"), hf)
    stats.update(nan_immu=float(np.isnan(hf[:, 0]).mean()), nan_head=float(np.isnan(hf[:, 6]).mean()),
                 nan_pressure=float(np.isnan(hf[:, 11]).mean()))

    # ---- UWB position + distance quality (native times)
    u = read_day_csv(rf"{RAW}\main_data\uwb\{tag}\{tag}_{d}.csv")
    ud = read_day_csv(rf"{RAW}\sub_data\uwb_distance\{tag}\{tag}_{d}.csv")
    if u is not None:
        u = u.dropna()
        q = pd.DataFrame(index=u.timestamp.unique())
        if ud is not None:
            ud = ud.replace(0.0, np.nan)
            g = ud.groupby("timestamp")
            q = pd.DataFrame({"n_anchors": g.distance_m.count(), "los": g.LOS_probability.mean(),
                              "rssi": g.RSSI_dBm.mean(), "dmin": g.distance_m.min()})
        m = u.merge(q, left_on="timestamp", right_index=True, how="left")
        arr = np.column_stack([m.timestamp - t0, m.coord_x_cm, m.coord_y_cm, m.coord_z_cm,
                               m.get("n_anchors", np.nan), m.get("los", np.nan), m.get("rssi", np.nan), m.get("dmin", np.nan)]).astype(np.float64)
    else:
        arr = np.zeros((0, 8))
    np.save(os.path.join(od, "uwb.npy"), arr)
    stats["uwb_n"] = len(arr)

    # ---- neck device temperature (native)
    t, v = per_cow_long(rf"{RAW}\sub_data\neck_dev_temp\{tag}.csv", t0, ["temperature_C"])
    np.save(os.path.join(od, "ntemp.npy"), np.column_stack([t - t0, v[:, 0]]).astype(np.float64))
    stats["ntemp_n"] = len(t)

    # ---- minute streams
    mn = np.full((1440, 6), np.nan, np.float32)
    an = read_day_csv(rf"{RAW}\main_data\ankle\{cow}\{cow}_{d}.csv")
    if an is not None:
        mn[:, 0:1] = to_grid(an.timestamp.to_numpy(), an[["lying"]].to_numpy(np.float32), t0, 1440, 60)
    t, v = per_cow_long(rf"{RAW}\sub_data\ankle_accel\{cow}.csv", t0, ["accel_x", "accel_y", "accel_z"])
    mn[:, 1:4] = to_grid(t, v, t0, 1440, 60)
    t, v = per_cow_long(rf"{RAW}\main_data\cbt\{cow}.csv", t0, ["temperature_C"])
    mn[:, 4:5] = to_grid(t, v, t0, 1440, 60)
    t, v = per_cow_long(rf"{RAW}\main_data\thi\average.csv", t0, ["THI"])
    mn[:, 5:6] = to_grid(t, v, t0, 1440, 60)
    np.save(os.path.join(od, "minute.npy"), mn)
    for i, k in enumerate(["lying", "ank_acc", "x", "y", "cbt", "thi"]):
        if k in ("x", "y"):
            continue
        stats[f"nan_{k}"] = float(np.isnan(mn[:, i]).mean())

    # ---- labels
    lp = rf"{RAW}\behavior_labels\individual\{cow}_{d}.csv"
    if os.path.exists(lp):
        lb = pd.read_csv(lp)
        lab = np.zeros(86400, np.int8)
        idx = (lb.timestamp.to_numpy() - t0).astype(np.int64)
        ok = (idx >= 0) & (idx < 86400)
        lab[idx[ok]] = lb.behavior.fillna(0).to_numpy()[ok].astype(np.int8)
        np.save(os.path.join(od, "labels.npy"), lab)
        stats["labelled_s"] = int((lab > 0).sum())
    return stats


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, d) for c in COWS for d in DAYS]
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        jobs = [("C03", "0725")]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            rows.append(r)
            print(i, r["cow"], r["day"], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "missingness.csv" if len(jobs) > 1 else "missingness_test.csv"), index=False)
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(dict(hf_cols=HF_COLS, minute_cols=["lying", "ank_ax", "ank_ay", "ank_az", "cbt", "thi"],
                       uwb_cols=["t", "x", "y", "z", "n_anchors", "los", "rssi", "dmin"],
                       cows=COWS, days=DAYS, tz=TZ, tag_map={c: "T" + c[1:] for c in COWS}), f, indent=1)
    print("done")
