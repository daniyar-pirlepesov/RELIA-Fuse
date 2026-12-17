"""BROJA partial information decomposition (Bertschinger, Rauh, Olbrich, Jost & Ay 2014) for a discrete joint P(y, x1, x2),
solved without external solvers: the optimisation set Delta_P = {Q : Q(y,x1) = P(y,x1), Q(y,x2) = P(y,x2)} is, for every y, a transport
polytope, so we run entropic mirror descent on f(Q) = I_Q(Y; X1,X2) = H(Y) - H_Q(Y|X1,X2) with a per-y Sinkhorn (KL) projection.
Gradient of -H_Q(Y|X1,X2) w.r.t. Q(y,x1,x2) is log Q(y|x1,x2) (+const). All information in bits.
Also: plug-in conditional total correlation TC(X1..XM | Y) with Miller-Madow bias correction."""
import numpy as np

LN2 = np.log(2)


def _H(p):
    p = p[p > 0]; return float(-(p * np.log(p)).sum())


def mi_y_x12(Q):
    """I(Y; X1,X2) in nats for Q[y, x1, x2]."""
    py = Q.sum((1, 2)); pxx = Q.sum(0)
    return _H(py) + _H(pxx.ravel()) - _H(Q.ravel())


def mi_y_x(Pyx):
    return _H(Pyx.sum(1)) + _H(Pyx.sum(0)) - _H(Pyx.ravel())


def _project(Q, r, c, iters=200, tol=1e-12):
    """KL projection of Q[y] onto {rows = r[y], cols = c[y]} for all y (Sinkhorn)."""
    for _ in range(iters):
        rs = Q.sum(2); Q = Q * np.where(rs > 0, r / np.where(rs > 0, rs, 1), 0)[:, :, None]
        cs = Q.sum(1); Q = Q * np.where(cs > 0, c / np.where(cs > 0, cs, 1), 0)[:, None, :]
        if np.abs(Q.sum(2) - r).max() < tol:
            break
    return Q


def broja(P, iters=3000, eta=0.5, tol=1e-10):
    P = P / P.sum()
    r, c, py = P.sum(2), P.sum(1), P.sum((1, 2))
    Q = np.where(py[:, None, None] > 0, r[:, :, None] * c[:, None, :] / np.where(py > 0, py, 1)[:, None, None], 0)
    f_old = mi_y_x12(Q)
    for it in range(iters):
        pxx = Q.sum(0, keepdims=True)
        cond = np.where(Q > 0, Q / np.where(pxx > 0, pxx, 1), 1)
        Qn = _project(Q * cond ** (-eta), r, c)
        f = mi_y_x12(Qn)
        if f > f_old + 1e-12:          # step too long: halve it
            eta /= 2
            if eta < 1e-4:
                break
            continue
        Q = Qn
        if f_old - f < tol:
            f_old = f; break
        f_old = f
    I = mi_y_x12(P); I1, I2 = mi_y_x(r), mi_y_x(c); Imin = f_old
    CI = I - Imin                      # synergistic
    UI1, UI2 = Imin - I2, Imin - I1    # unique
    SI = I1 - UI1                      # shared (redundant)
    return dict(I=I / LN2, I1=I1 / LN2, I2=I2 / LN2, syn=CI / LN2, red=SI / LN2, uni1=UI1 / LN2, uni2=UI2 / LN2, iters=it + 1,
                feas=float(max(np.abs(Q.sum(2) - r).max(), np.abs(Q.sum(1) - c).max())))


def joint_counts(y, xs, K):
    """counts array over (y, x1, ..., xM)"""
    idx = np.ravel_multi_index((y,) + tuple(xs), (K,) * (len(xs) + 1))
    return np.bincount(idx, minlength=K ** (len(xs) + 1)).reshape((K,) * (len(xs) + 1))


def _H_mm(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts[counts > 0] / n
    return float(-(p * np.log(p)).sum() + ((counts > 0).sum() - 1) / (2 * n))


def tc_given_y(y, xs, mm=True):
    """TC(X1..XM | Y) = sum_m H(X_m|Y) - H(X1..XM|Y), plug-in (mm=False) or Miller-Madow per y-cell, in bits."""
    H = _H_mm if mm else (lambda c: _H(c[c > 0] / c.sum()) if c.sum() else 0.0)
    tot = 0.0; N = len(y)
    for v in np.unique(y):
        s = y == v; w = s.sum() / N
        cols = [x[s] for x in xs]
        hm = sum(H(np.bincount(x)) for x in cols)
        _, joint = np.unique(np.stack(cols, 1), axis=0, return_counts=True)
        tot += w * (hm - H(joint))
    return tot / LN2


if __name__ == "__main__":
    def gate(fn):
        P = np.zeros((2, 2, 2))
        for a in (0, 1):
            for b in (0, 1):
                P[fn(a, b), a, b] += .25
        return P
    for nm, fn in (("XOR", lambda a, b: a ^ b), ("AND", lambda a, b: a & b), ("COPY-X1", lambda a, b: a)):
        print(nm, {k: round(v, 4) for k, v in broja(gate(fn)).items()})
    # RDN: x1 = x2 = y
    P = np.zeros((2, 2, 2)); P[0, 0, 0] = P[1, 1, 1] = .5
    print("RDN", {k: round(v, 4) for k, v in broja(P).items()})
    # random check of identities and a known bound
    rng = np.random.default_rng(0); P = rng.random((5, 5, 5)) ** 3
    d = broja(P); print("random", {k: round(v, 4) for k, v in d.items()}, "sum check", round(d["syn"] + d["red"] + d["uni1"] + d["uni2"] - d["I"], 10))
