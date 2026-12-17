"""Uncertainty for the synergy test (v6).

For every kit in results_red/rule_test_42.csv (+ ufro kits if present):
  * per held-out unit synergy d_c = F_joint,c - F_product,c (out-of-group GBM posteriors, cached by synergy.py)
  * cluster bootstrap (resampling held-out units) 95% CI of Syn
  * per-unit Dempster-minus-attention gap from the fusion runs (seed-averaged where several seeds exist), with CI
  * three-way rule: Dempster if CI(Syn) < 0, attention if CI(Syn) > 0, otherwise 'undecided'
Writes results_red/syn_ci.csv.
usage: python syn_ci.py
"""
import os, glob, json
import numpy as np, pandas as pd
from data import ROOT
from metrics import macro_f1

OD = os.path.join(ROOT, "results_red")
SUBS = {"mmcows": None, "pamap2": "p2", "mhealth": "mh", "dsads": "ds", "wisdm": "wi", "ufro": "uf"}
FULL = {"mmcows": "imu,head,baro,uwb,ntemp,ankle,cbt,thi", "pamap2": "hand,chest,ankle,hr,temp", "mhealth": "chest,ecg,ankle,arm",
        "dsads": "torso,rarm,larm,rleg,lleg", "wisdm": "pacc,pgyr,wacc,wgyr", "ufro": "bacc,bgyr,bori,macc,mgyr,mmag"}
B = 5000
rng = np.random.default_rng(0)
_W = {}


def win(ds):
    if ds not in _W:
        s = SUBS[ds]
        W = dict(np.load(os.path.join(ROOT, "data", s, "windows.npz") if s else os.path.join(ROOT, "data", "windows", "labelled_s10.npz")))
        _W[ds] = (W["y"], W["cow"])
    return _W[ds]


def per_unit_syn(ds, kit):
    y, g = win(ds); CL = np.unique(y); S = kit.split(",")
    ld = lambda mods: np.load(os.path.join(OD, f"oof_{ds}_{'-'.join(mods)}.npy"))
    Pj = ld(S); lp = sum(np.log(np.clip(ld([m]), 1e-6, 1)) for m in S)
    pj, pp = CL[Pj.argmax(1)], CL[lp.argmax(1)]
    U = sorted(np.unique(g))
    return np.array([macro_f1(y[g == c], pj[g == c]) - macro_f1(y[g == c], pp[g == c]) for c in U])


def per_unit_f1(ds, v, kit):
    rd = "runs_" + SUBS[ds] if SUBS[ds] else "runs"
    kt = "" if kit == FULL[ds] else "_K" + kit.replace(",", "-")
    out = {}
    for f in glob.glob(os.path.join(ROOT, rd, f"{v}{kt}_lf1.0_f*_s*", "summary.json")):
        j = json.load(open(f)); out.setdefault(j["fold"], []).append(j["test_f1"])
    return {k: float(np.mean(v)) for k, v in out.items()}, (max(len(v) for v in out.values()) if out else 0)


def boot(x):
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


if __name__ == "__main__":
    K = pd.read_csv(os.path.join(OD, "rule_test_42.csv"))
    extra = os.path.join(OD, "rule_test_ufro.csv")
    if os.path.exists(extra):
        K = pd.concat([K, pd.read_csv(extra)], ignore_index=True)
    rows = []
    for _, r in K.iterrows():
        d = per_unit_syn(r.ds, r.kit)
        T, ns = per_unit_f1(r.ds, "tmc", r.kit); E, _ = per_unit_f1(r.ds, "equal", r.kit)
        k = sorted(set(T) & set(E)); gap = np.array([T[i] - E[i] for i in k])
        lo, hi = boot(d); glo, ghi = boot(gap)
        rule = "Dempster" if hi < 0 else ("attention" if lo > 0 else "undecided")
        better = "Dempster" if gap.mean() > 0 else "attention"
        rows.append(dict(ds=r.ds, kit=r.kit, round=r.get("round", np.nan), syn=d.mean(), syn_lo=lo, syn_hi=hi, gap=gap.mean(), gap_lo=glo,
                         gap_hi=ghi, seeds=ns, tmc=np.mean([T[i] for i in k]), equal=np.mean([E[i] for i in k]), rule3=rule,
                         better=better, gap_sig=(glo > 0) or (ghi < 0)))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OD, "syn_ci.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string())
    dec = R[R.rule3 != "undecided"]
    print("decided", len(dec), "of", len(R), "correct", int((dec.rule3 == dec.better).sum()),
          "| undecided:", len(R) - len(dec), "mean |gap| undecided", round(R[R.rule3 == "undecided"].gap.abs().mean(), 4),
          "decided", round(dec.gap.abs().mean(), 4))
    print("gaps significant (CI excludes 0):", int(R.gap_sig.sum()), "of", len(R))
