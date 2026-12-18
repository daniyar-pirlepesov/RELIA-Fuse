"""Resample-to-common-grid baselines (the conventional multi-rate pipeline RELIA-Fuse is compared against).

All modalities are put on one 2 Hz grid over the 10 s window (20 steps):
  10 Hz streams -> masked mean of the 5 samples in each step
  low-rate streams -> sample-and-hold (forward fill) of the last observation at or before the step,
                      taken from the same history buffer the native-rate model sees.
Per step and modality we also keep an observed flag and the time since the last observation (delta).

  grid_tf : early-fusion Transformer on the grid (values, masks, log-delta)  -- "resample + fuse" baseline
  grud    : GRU-D (Che et al., Sci. Rep. 2018), the standard RNN for irregular / missing multivariate series
Both output a softmax posterior, packed in the same dict as ReliaFuse so eval code is shared.
"""
import os
import torch, torch.nn as nn, torch.nn.functional as F
from model import HF, LF, MODS, CTX_S, K, WIN, RATE, STEM

SPS = 5 if WIN == 10.0 else STEM  # hf samples per grid step (5 on MmCows, 10 on PAMAP2)
G = int(RATE * WIN) // SPS        # grid steps (20 / 25)
DT = SPS / RATE                   # seconds per step (0.5 / 0.2)
CH = {m: HF.get(m, LF.get(m)) + (1 if m == "baro" else 0) for m in MODS}
C = sum(CH.values())  # 28 value channels
M = len(MODS)


def to_grid(B, with_ever=False):
    """-> X (N,G,C) values (0 where never observed), Mk (N,G,M) fresh-observation flags,
    D (N,G,M) seconds since last observation (capped), absent (N,M)
    [, E (N,G,M) ever-observed flag: 1 once the stream has had at least one valid observation at or before the step].
    E was added after v1.0-submitted: Grid-TF previously used D < 599 as its 'seen' flag, which is also true for
    streams that were never observed (initial D = CTX_S for high-rate streams, 2*CTX_S = 240/120 s for UWB / neck temperature)."""
    xs, ms, ds, ab, ev = [], [], [], [], []
    step_age = WIN - DT * (torch.arange(G, device=B[MODS[0]].device) + 1)  # age of each step's end
    for m in MODS:
        if m in HF:
            x, v = B[m], B[m + "_m"]
            if m == "baro":
                x = torch.cat([x, B["baro_lvl"][:, None, None].expand(-1, x.shape[1], 1)], -1)
            N = x.shape[0]
            xv = (x * v[..., None]).view(N, G, SPS, -1).sum(2)
            cnt = v.view(N, G, SPS).sum(2)
            obs = cnt > 0
            xg = xv / cnt.clamp(min=1)[..., None]
            # forward fill inside the window
            last = torch.zeros_like(xg[:, 0]); d = torch.full_like(cnt[:, 0], float(CTX_S[m]))
            X_, D_ = [], []
            for g in range(G):
                last = torch.where(obs[:, g, None], xg[:, g], last)
                d = torch.where(obs[:, g], torch.zeros_like(d), d + DT)
                X_.append(last); D_.append(d)
            xs.append(torch.stack(X_, 1)); ds.append(torch.stack(D_, 1)); ms.append(obs.float())
            ab.append(~obs.any(1))
            ev.append(torch.cummax(obs.float(), 1).values)
        else:
            x, v, age = B[m], B[m + "_m"] > 0, B[m + "_age"] * CTX_S[m]
            N, T, _ = x.shape
            # for each step: most recent valid token with age >= step_age
            ok = v[:, None, :] & (age[:, None, :] >= step_age[None, :, None] - 1e-6)  # N,G,T
            score = torch.where(ok, -age[:, None, :], torch.full_like(age[:, None, :].expand(-1, G, -1), -1e9))
            idx = score.argmax(-1)                                        # N,G
            has = ok.any(-1)
            xg = torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1])) * has[..., None]
            ag = torch.gather(age, 1, idx)
            d = torch.where(has, ag - step_age[None], torch.full_like(ag, float(CTX_S[m]) * 2))
            xs.append(xg); ds.append(d); ms.append((has & (d < DT)).float())
            ab.append(~v.any(1))
            ev.append(has.float())
    out = (torch.cat(xs, -1), torch.stack(ms, -1), torch.stack(ds, -1).clamp(max=600.0), torch.stack(ab, -1))
    return out + (torch.stack(ev, -1),) if with_ever else out


def backward_gaps(Mk, D):
    """BRITS reverse pass: time to the NEXT observation, laid out in reversed time order.
    Mk, D: (N,G,M) forward fresh-observation flags and forward gaps. Returns Db (N,G,M) for the reversed
    sequence: 0 at observed steps, otherwise seconds until the next observation in forward time; steps with no
    later observation inside the window start from the same initial value the forward pass uses for an
    unobserved start (CTX_S of the stream) and grow by DT, mirroring the forward convention."""
    Mr = Mk.flip(1)
    init = torch.tensor([float(CTX_S[m]) for m in MODS], device=Mk.device)
    d = init.expand(Mk.shape[0], -1).clone()
    out = []
    for g in range(Mr.shape[1]):
        o = Mr[:, g] > 0
        d = torch.where(o, torch.zeros_like(d), d + DT)
        out.append(d)
    return torch.stack(out, 1).clamp(max=600.0)


def _expand(Mk):  # per-modality -> per-channel
    return torch.cat([Mk[..., i:i + 1].expand(*Mk.shape[:-1], CH[m]) for i, m in enumerate(MODS)], -1)


def _pack(logits, absent):
    p = logits.softmax(-1)
    N = p.shape[0]
    return dict(alpha=p + 1e-6, u=1 - p.max(-1).values, logits=logits, r=torch.zeros(N, M, device=p.device),
                absent=absent, att=None)


class GridTF(nn.Module):
    def __init__(self, d=128, layers=4, heads=4):
        super().__init__()
        self.inp = nn.Linear(C + 2 * M, d)
        self.pos = nn.Parameter(torch.randn(1, G, d) * 0.02)
        el = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(el, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, K))

    def forward(self, B, drop=None):
        X, Mk, D, ab, E = to_grid(B, with_ever=True)
        seen = E  # explicit ever-observed flag (v1.0-submitted used D < 599, true even for never-observed streams)
        h = self.inp(torch.cat([X, seen, torch.log1p(D) / 5], -1)) + self.pos
        h = self.enc(h).mean(1)
        return _pack(self.out(h), ab)


class GRUD(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        # In v1.0-submitted gx = bx = 0, so exp(-relu(gx*gap + bx)) started at the kink of relu with zero
        # gradient and the input-decay path never trained. gx now starts at small positive values (active region).
        self.gx = nn.Parameter(torch.empty(C).uniform_(0.01, 0.1))  # diagonal input decay
        self.bx = nn.Parameter(torch.zeros(C))
        self.gh = nn.Linear(C, d)                   # hidden decay
        self.cell = nn.GRUCell(2 * C, d)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, K))
        self.d = d

    def forward(self, B, drop=None):
        X, Mk, D, ab = to_grid(B)
        mc, dc = _expand(Mk), _expand(D)
        N = X.shape[0]
        h = torch.zeros(N, self.d, device=X.device)
        for g in range(G):
            gx = torch.exp(-F.relu(self.gx * dc[:, g] + self.bx))
            xh = mc[:, g] * X[:, g] + (1 - mc[:, g]) * gx * X[:, g]   # X holds last value; decays to mean 0
            h = h * torch.exp(-F.relu(self.gh(dc[:, g])))
            h = self.cell(torch.cat([xh, mc[:, g]], -1), h)
        return _pack(self.out(h), ab)


class RITS(nn.Module):
    """One direction of BRITS (Cao et al., NeurIPS 2018): recurrent imputation + feature regression."""

    def __init__(self, d):
        super().__init__()
        self.gh = nn.Linear(C, d)
        # same dead-start problem as GRU-D (gx = bx = 0); initialised in the active region as well
        self.gx = nn.Parameter(torch.empty(C).uniform_(0.01, 0.1)); self.bx = nn.Parameter(torch.zeros(C))
        self.hist = nn.Linear(d, C)
        self.feat = nn.Linear(C, C)
        self.comb = nn.Linear(2 * C, C)
        self.cell = nn.LSTMCell(2 * C, d)
        self.d = d
        self.register_buffer("offdiag", 1 - torch.eye(C))

    def forward(self, X, mc, dc):
        N, T, _ = X.shape
        h = c = torch.zeros(N, self.d, device=X.device)
        imp, loss = [], 0.0
        den = mc.sum().clamp(min=1)
        for t in range(T):
            x, m, d = X[:, t], mc[:, t], dc[:, t]
            h = h * torch.exp(-F.relu(self.gh(d)))
            xh = self.hist(h)
            xc = m * x + (1 - m) * xh
            zh = F.linear(xc, self.feat.weight * self.offdiag, self.feat.bias)
            gx = torch.exp(-F.relu(self.gx * d + self.bx))
            beta = torch.sigmoid(self.comb(torch.cat([gx, m], -1)))
            ch = beta * zh + (1 - beta) * xh
            loss = loss + (((x - xh).abs() + (x - zh).abs() + (x - ch).abs()) * m).sum() / den
            cc = m * x + (1 - m) * ch
            imp.append(cc)
            h, c = self.cell(torch.cat([cc, m], -1), (h, c))
        return h, torch.stack(imp, 1), loss


class BRITS(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.f, self.b = RITS(d), RITS(d)
        self.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, K))

    def forward(self, B, drop=None):
        X, Mk, D, ab = to_grid(B)
        mc, dc = _expand(Mk), _expand(D)
        hf, impf, lf = self.f(X, mc, dc)
        # backward direction: time-reverse. v1.0-submitted fed dc.flip(1), the forward
        # time-since-last-observation; the reverse pass needs the time to the next observation.
        dcb = _expand(backward_gaps(Mk, D))
        hb, impb, lb = self.b(X.flip(1), mc.flip(1), dcb)
        cons = (impf - impb.flip(1)).abs().mean()
        o = _pack(self.out(torch.cat([hf, hb], -1)), ab)
        o["aux"] = float(os.environ.get("BRITS_AUX", "0.3")) * (lf + lb + 0.1 * cons) / X.shape[1]
        return o


GRID = {"grid_tf": GridTF, "grud": GRUD, "brits": BRITS}


def make(variant):
    if variant in GRID:
        return GRID[variant]()
    from model import ReliaFuse
    v = {"softmax": "relia", "noaug": "relia", "norelsup": "relia"}.get(variant, variant)
    return ReliaFuse(variant=v)



