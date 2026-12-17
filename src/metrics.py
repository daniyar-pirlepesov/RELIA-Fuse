"""Shared metrics. Macro-F1 averages over the classes present in the held-out cow's
ground truth (a class a cow never shows would otherwise count as F1 = 0)."""
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score


def macro_f1(y, p):
    labs = np.unique(y)
    return float(f1_score(y, p, average="macro", labels=labs, zero_division=0))


def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    acc = (pred == y).astype(float)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def nll(prob, y):
    return float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-8, 1)).mean())


def risk_coverage(prob, y, unc=None, covs=(1.0, 0.9, 0.8, 0.7, 0.5)):
    score = -prob.max(1) if unc is None else unc
    o = np.argsort(score)
    out = {}
    for c in covs:
        k = o[: max(1, int(len(o) * c))]
        out[c] = macro_f1(y[k], prob[k].argmax(1))
    return out


def _K():
    from model import K
    return K


def all_metrics(prob, y, unc=None):
    p = prob.argmax(1)
    return dict(macro_f1=macro_f1(y, p), bacc=float(balanced_accuracy_score(y, p)), ece=ece(prob, y), nll=nll(prob, y),
                per_class=[float(x) for x in f1_score(y, p, average=None, labels=range(_K()), zero_division=np.nan)],
                rc=risk_coverage(prob, y, unc))

