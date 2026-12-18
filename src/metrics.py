"""Shared metrics. Macro-F1 averages over the classes present in the held-out cow's
ground truth (a class a cow never shows would otherwise count as F1 = 0)."""
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score


def macro_f1(y, p, labels=None):
    labs = np.unique(y) if labels is None else labels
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


def risk_coverage(prob, y, unc=None, covs=(1.0, 0.9, 0.8, 0.7, 0.5), fixed_labels=True):
    """Macro-F1 on the most confident fraction c of windows.
    The class set is that of the full held-out y at every coverage level, so a class whose
    windows are all rejected counts as F1 = 0 instead of silently leaving the average (fixed_labels=False is
    the v1.0-submitted behaviour, kept for the old-vs-new comparison)."""
    score = -prob.max(1) if unc is None else unc
    o = np.argsort(score)
    labs = np.unique(y) if fixed_labels else None
    out = {}
    for c in covs:
        k = o[: max(1, int(len(o) * c))]
        out[c] = macro_f1(y[k], prob[k].argmax(1), labels=labs)
    return out


def coverage_by_class(prob, y, unc=None, c=0.9, K=None):
    """Fraction of each class's windows kept at coverage c."""
    score = -prob.max(1) if unc is None else unc
    o = np.argsort(score)
    keep = np.zeros(len(y), bool); keep[o[: max(1, int(len(o) * c))]] = True
    K = K or int(y.max()) + 1
    return [float(keep[y == k].mean()) if (y == k).any() else np.nan for k in range(K)]


def _K():
    from model import K
    return K


def all_metrics(prob, y, unc=None):
    p = prob.argmax(1)
    return dict(macro_f1=macro_f1(y, p), bacc=float(balanced_accuracy_score(y, p)), ece=ece(prob, y), nll=nll(prob, y),
                per_class=[float(x) for x in f1_score(y, p, average=None, labels=range(_K()), zero_division=np.nan)],
                rc=risk_coverage(prob, y, unc))

