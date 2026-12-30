"""Out-of-distribution sensor faults (M6, never seen in training): detect-then-drop.

Idea: the network was trained to cope with *missing* modalities (M1-M5) but has never seen *wrong* data.
Per window and modality we score how suspicious the modality is, without any fault labels:
  conflict : Dempster-Shafer conflict between the modality's evidential opinion and the combination of the others
  1 - r    : learned reliability
  u_m      : modality vacuity
Thresholds are set on CLEAN windows of the validation group (false-alarm rate 1% per modality), so no fault
example is ever used. Flagged modalities are then masked (turned into 'missing', which the model knows how to
handle) and the window is re-classified.

Outputs results[_p2]/detect_<prefix>.csv: fault-detection AUROC per score/modality, and
results[_p2]/dropfix_<prefix>.csv: macro-F1 on clean / M6 (and M5 sanity) with and without detect-then-drop.
"""
import os, sys, glob, json
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from paths import ROOT
from metrics import macro_f1
from model import MODS, K
from baselines import make
import eval_scen as E

dev = "cuda"
FAR = float(os.environ.get("FAR", "0.01"))


def opinions(net, X):
    """-> p (N,K) fused, A (N,M,K), r (N,M), absent (N,M)."""
    P, A, R, AB = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(X[MODS[0]]), 1024):
            B = {k: torch.from_numpy(np.ascontiguousarray(v[s:s + 1024])).to(dev) for k, v in X.items()}
            o = net(B)
            P.append((o["alpha"] / o["alpha"].sum(-1, keepdim=True)).cpu()); A.append(o["alpha_m"].cpu())
            R.append(o["r"].cpu()); AB.append(o["absent"].cpu())
    return torch.cat(P).numpy(), torch.cat(A), torch.cat(R).numpy(), torch.cat(AB).numpy()


def conflict(A, absent):
    """DS conflict of each modality's opinion against the reduced-DS combination of all other present ones."""
    A = A.clone(); A[torch.from_numpy(absent)] = 1.0  # vacuous
    S = A.sum(-1, keepdim=True); b = (A - 1) / S; u = K / S
    N, M, _ = A.shape
    out = np.zeros((N, M), np.float32)
    for m in range(M):
        idx = [j for j in range(M) if j != m]
        bF, uF = b[:, idx[0]], u[:, idx[0]]
        for j in idx[1:]:
            b2, u2 = b[:, j], u[:, j]
            C = bF.sum(-1, keepdim=True) * b2.sum(-1, keepdim=True) - (bF * b2).sum(-1, keepdim=True)
            den = (1 - C).clamp(min=1e-6)
            bF = (bF * b2 + bF * u2 + b2 * uF) / den; uF = uF * u2 / den
        bm = b[:, m]
        out[:, m] = (bm.sum(-1) * bF.sum(-1) - (bm * bF).sum(-1)).numpy()
    return out


SMOOTH = int(os.environ.get("SMOOTH", "30"))  # windows (~5 min at 10 s stride)


def causal_mean(v, end, ab):
    """Causal running mean over the previous SMOOTH windows (time-ordered), ignoring absent entries."""
    o = np.argsort(end, kind="stable"); out = np.empty_like(v)
    vv = np.where(ab[o], 0, v[o]); cc = (~ab[o]).astype(np.float32)
    cs, cn = np.cumsum(vv, 0), np.cumsum(cc, 0)
    lag = lambda a: np.vstack([np.zeros((SMOOTH, a.shape[1]), a.dtype), a[:-SMOOTH]]) if len(a) > SMOOTH else np.zeros_like(a)
    out[o] = (cs - lag(cs)) / np.maximum(cn - lag(cn), 1)
    return out


def scores(net, X, end):
    p, A, r, ab = opinions(net, X)
    S = A.sum(-1); u = (K / S).numpy()
    c = conflict(A, ab)
    return p, dict(conflict=c, conflict_s=causal_mean(c, end, ab), unrel=1 - r, vacuity=u), ab


def masked(X, flag):
    X = dict(X)
    for i, m in enumerate(MODS):
        X[m + "_m"] = X[m + "_m"] * (~flag[:, i])[:, None].astype(np.float32)
    return X


def faulted(Xc, Xf):
    return np.stack([np.abs(Xf[m] - Xc[m]).reshape(len(Xc[m]), -1).mean(1) > 0.05 for m in MODS], 1)


def run(prefix):
    runs = sorted(glob.glob(os.path.join(E.RUNS, prefix + "_f*_s*")))
    det, fix = [], []
    for rd in runs:
        a = json.load(open(os.path.join(rd, "summary.json")))
        net = make(a["variant"]).to(dev).eval()
        net.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=dev), strict=False)
        f, va = a["fold"], (a["fold"] + 1) % E.NG
        Xv = {k: v[E.W["cow"] == va] for k, v in E.W.items() if k not in ("cow", "end", "y")}
        _, sv, abv = scores(net, Xv, E.W["end"][E.W["cow"] == va])
        thr = {k: np.array([np.quantile(v[~abv[:, i], i], 1 - FAR) if (~abv[:, i]).sum() > 20 else np.inf
                            for i in range(len(MODS))]) for k, v in sv.items()}
        y = E.W["y"][E.W["cow"] == f]; end = E.W["end"][E.W["cow"] == f]
        Xc = None
        for sc, sev, sd, X in E.test_sets(f, ["M5", "M6"]):
            if sc == "clean":
                Xc = X
            p, s, ab = scores(net, X, end)
            row = dict(method=prefix, fold=f, model_seed=a["seed"], scenario=sc, severity=sev, seed=sd, f1=macro_f1(y, p.argmax(1)))
            for k in ("conflict", "conflict_s", "unrel"):
                flag = (s[k] > thr[k][None]) & ~ab
                p2_, _, _ = scores(net, masked(X, flag), end)
                row[f"f1_drop_{k}"] = macro_f1(y, p2_.argmax(1)); row[f"flag_rate_{k}"] = float(flag.mean())
            fix.append(row)
            if sc == "M6":
                gt = faulted(Xc, X) & ~ab
                for k, v in s.items():
                    for i, m in enumerate(MODS):
                        g = gt[:, i]
                        if 0 < g.sum() < len(g):
                            det.append(dict(method=prefix, fold=f, severity=sev, seed=sd, score=k, modality=m,
                                            auroc=roc_auc_score(g, v[:, i]), prevalence=float(g.mean())))
        print(prefix, f, a["seed"], flush=True)
    dd, ff = pd.DataFrame(det), pd.DataFrame(fix)
    tag = os.environ.get("TAG", "")
    dd.to_csv(os.path.join(E.RES, f"detect{tag}_{prefix}.csv"), index=False)
    ff.to_csv(os.path.join(E.RES, f"dropfix{tag}_{prefix}.csv"), index=False)
    print(dd.groupby(["score", "modality"]).auroc.mean().unstack().round(3).to_string())
    print(ff.groupby(["scenario", "severity"])[[c for c in ff.columns if c.startswith("f1")]].mean().round(3).to_string())


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)

