"""RELIA-Fuse (manuscript Section 3) and the neural baselines that share its encoders.

Inputs: window dicts from data.DayView.window (stacked, as torch tensors).
Modalities: imu, head, baro (10 Hz, 100 samples) -> conv stem, 20 tokens of 0.5 s
            uwb (8), ntemp (4), ankle/cbt/thi (5) -> linear tokens
Every token gets f_m(x) + phi(age) + psi(gap) (eq. 3.2).
"""
import math, os
import torch, torch.nn as nn, torch.nn.functional as F

DS = os.environ.get("DS", "mmcows")
if DS == "pamap2":  # second benchmark (src/p2): 3 IMUs at 50 Hz + heart rate and skin temperature at low rate
    K = 12
    HF = {"hand": 9, "chest": 9, "ankle": 9}
    LF = {"hr": 1, "temp": 3}
    CTX_S = {"hand": 5, "chest": 5, "ankle": 5, "hr": 30, "temp": 30}
    EXPECTED = {"hand": 25, "chest": 25, "ankle": 25, "hr": 30, "temp": 15}
    STEM, WIN, RATE = 10, 5.0, 50.0  # 0.2 s tokens, 5 s windows
elif DS == "mhealth":  # third benchmark (src/mh_prep.py): chest acc, ECG, ankle and wrist IMUs, all 50 Hz
    K = 12
    HF = {"chest": 3, "ecg": 2, "ankle": 9, "arm": 9}
    LF = {}
    CTX_S = {m: 5 for m in HF}
    EXPECTED = {m: 25 for m in HF}
    STEM, WIN, RATE = 10, 5.0, 50.0
elif DS == "dsads":  # v4 benchmark (src/ext_prep.py): five body-worn IMUs at 25 Hz, 5 s windows
    K = 19
    HF = {"torso": 9, "rarm": 9, "larm": 9, "rleg": 9, "lleg": 9}
    LF = {}
    CTX_S = {m: 5 for m in HF}
    EXPECTED = {m: 25 for m in HF}
    STEM, WIN, RATE = 5, 5.0, 25.0  # 0.2 s tokens
elif DS == "wisdm":  # v4 benchmark: phone and watch accelerometer + gyroscope at 20 Hz, unsynchronised clocks, 10 s windows
    K = 18
    HF = {"pacc": 3, "pgyr": 3, "wacc": 3, "wgyr": 3}
    LF = {}
    CTX_S = {m: 10 for m in HF}
    EXPECTED = {m: 20 for m in HF}
    STEM, WIN, RATE = 10, 10.0, 20.0  # 0.5 s tokens
elif DS == "ufro":  # v6 second cattle dataset (Morales-Vargas et al. 2025): two collar IMUs at 10 Hz, 5 s windows
    K = 4
    HF = {"bacc": 6, "bgyr": 3, "bori": 7, "macc": 3, "mgyr": 3, "mmag": 3}
    LF = {}
    CTX_S = {m: 5 for m in HF}
    EXPECTED = {m: 10 for m in HF}
    STEM, WIN, RATE = 5, 5.0, 10.0  # 0.5 s tokens
elif DS in ("arm20c", "arm20e"):  # v7 third cattle dataset (Arablouei et al.): only per-window features are public -> one token per sensor
    K = 5
    HF = {}
    LF = {"cacc": 6, "gnss": 3} if DS == "arm20c" else {"eacc": 9, "gnss": 3}
    CTX_S = {m: 5 for m in LF}
    EXPECTED = {m: 1 for m in LF}
    STEM, WIN, RATE = 1, 5.0, 1.0
else:
    K = 7
    HF = {"imu": 6, "head": 6, "baro": 1}
    LF = {"uwb": 7, "ntemp": 1, "ankle": 4, "cbt": 1, "thi": 1}
    CTX_S = {"imu": 10, "head": 10, "baro": 10, "uwb": 120, "ntemp": 60, "ankle": 300, "cbt": 300, "thi": 300}
    EXPECTED = {"imu": 20, "head": 20, "baro": 20, "uwb": 8, "ntemp": 4, "ankle": 5, "cbt": 5, "thi": 5}
    STEM, WIN, RATE = 5, 10.0, 10.0  # 10 Hz samples per hf token (0.5 s)
MODS = list(HF) + list(LF)
# sensor-subset experiments: KEEP="hand,ankle" builds the model on these modalities only (others are never seen)
KEEP = [m for m in os.environ.get("KEEP", "").split(",") if m] or MODS
SUB = {"pamap2": "p2", "mhealth": "mh", "dsads": "ds", "wisdm": "wi", "ufro": "uf", "arm20c": "a20c", "arm20e": "a20e"}.get(DS)  # data/<SUB>, runs_<SUB>, results_<SUB>
RUNS_DIR = "runs_" + SUB if SUB else "runs"
RES_DIR = "results_" + SUB if SUB else "results"


class TimeEnc(nn.Module):
    """Learnable Fourier encoding of a non-negative time in seconds (log-compressed)."""

    def __init__(self, d, n=16):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n) * 2.0)
        self.b = nn.Parameter(torch.rand(n) * 6.28)
        self.lin = nn.Linear(2 * n, d)

    def forward(self, t):
        x = torch.log1p(t.clamp(min=0)).unsqueeze(-1) * self.w + self.b
        return self.lin(torch.cat([torch.sin(x), torch.cos(x)], -1))


def tokens_from_batch(B, m):
    """-> x (N,T,C), age_s (N,T), valid (N,T) for modality m."""
    if m in HF:
        x, v = B[m], B[m + "_m"]
        if m == "baro":
            x = torch.cat([x, (B["baro_lvl"][:, None, None] * v[..., None])], -1)
        N, T, C = x.shape
        age = (WIN - (torch.arange(T, device=x.device) + 0.5) / RATE).expand(N, T)
        return x, age, v
    return B[m], B[m + "_age"] * CTX_S[m], B[m + "_m"]


class ModalityEncoder(nn.Module):
    def __init__(self, m, d=64, layers=1, heads=4):
        super().__init__()
        self.m = m
        cin = HF.get(m, LF.get(m)) + (1 if m == "baro" else 0)
        if m in HF:
            self.stem = nn.Sequential(nn.Conv1d(cin + 1, d, STEM * 2 - 1, padding=STEM - 1), nn.GELU(),
                                      nn.Conv1d(d, d, STEM, stride=STEM))
        else:
            self.stem = nn.Linear(cin, d)
        self.phi, self.psi = TimeEnc(d), TimeEnc(d)
        el = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(el, layers)
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)
        self.null = nn.Parameter(torch.zeros(1, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x, age, valid):
        if self.m in HF:
            h = self.stem(torch.cat([x * valid[..., None], valid[..., None]], -1).transpose(1, 2)).transpose(1, 2)
            N, T = h.shape[:2]
            v = valid.view(N, T, STEM).amax(-1)
            age = age.view(N, T, STEM).mean(-1)
        else:
            h, v = self.stem(x), valid
        # gap since previous observed token (seconds); first observed token: gap = age to context start
        N, T = v.shape
        prev = _prev_observed(age, v, CTX_S[self.m])
        gap = (prev - age).clamp(min=0)
        h = h + self.phi(age) + self.psi(gap)  # (ages in seconds for every dataset)
        pad = v <= 0
        allpad = pad.all(1)
        pad2 = pad.clone()
        pad2[allpad, 0] = False  # avoid NaN in attention; output replaced by null below
        h = self.enc(h, src_key_padding_mask=pad2)
        self.last_h, self.last_pad = h, pad  # token states for token-level fusion baselines
        z, _ = self.pool(self.q.expand(N, -1, -1), h, h, key_padding_mask=pad2)
        z = self.norm(z[:, 0])
        z = torch.where(allpad[:, None], self.null.expand(N, -1), z)
        # reliability cues
        density = v.sum(1) / EXPECTED[self.m]
        stale = torch.where(allpad, torch.full_like(age[:, 0], float(CTX_S[self.m]) * 2),
                            torch.where(v > 0, age, torch.full_like(age, 1e9)).amin(1))
        return z, density, stale, allpad


def _prev_observed(age, v, ctx):
    """Age of the most recent earlier observed token (tokens ordered old->new)."""
    N, T = age.shape
    out = torch.full_like(age, float(ctx))
    last = torch.full_like(age[:, 0], float(ctx))
    for t in range(T):
        out[:, t] = last
        last = torch.where(v[:, t] > 0, age[:, t], last)
    return out


class EvidentialHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, K))

    def forward(self, z):
        e = F.softplus(self.l(z))
        a = e + 1
        S = a.sum(-1, keepdim=True)
        return a, (K / S).squeeze(-1)


class GatedAttention(nn.Module):
    """Multi-head attention with additive log-reliability bias on keys (eq. 3.5)."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))

    def forward(self, x, logr):
        N, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(N, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        A = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk) + logr[:, None, None, :]
        att = A.softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(N, L, D)
        x = x + self.o(y)
        return x + self.ff(self.ln2(x)), att


class ReliaFuse(nn.Module):
    """variant: 'relia' (full) | 'equal' (no reliability, r=1 for present) | 'concat' (MLP on z's)
    use_evidential: False -> softmax heads (ablation)."""

    def __init__(self, d=64, variant="relia", use_evidential=True, mods=None):
        super().__init__()
        self.mods, self.variant, self.evi = list(mods or KEEP), variant, use_evidential
        self.enc = nn.ModuleDict({m: ModalityEncoder(m, d) for m in self.mods})
        self.heads = nn.ModuleDict({m: EvidentialHead(d) for m in self.mods})
        self.memb = nn.Parameter(torch.randn(len(self.mods), 8) * 0.1)
        self.rel = nn.Sequential(nn.Linear(3 + 2 + 8, 32), nn.GELU(), nn.Linear(32, 1))
        self.fus_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mod_pos = nn.Parameter(torch.randn(1, len(self.mods), d) * 0.02)
        self.fuse = nn.ModuleList([GatedAttention(d) for _ in range(2)])
        self.concat = nn.Sequential(nn.Linear(d * len(self.mods), 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, d))
        self.head_F = EvidentialHead(d)
        self.beta = nn.Parameter(torch.tensor(0.5413))  # softplus -> 1.0
        if variant in ("cadf", "cadf2", "cadf3"):  # conflict-adaptive gate: label-free evidential statistics -> P(attention branch)
            M_ = len(self.mods); npair = M_ * (M_ - 1) // 2
            self.gate = nn.Sequential(nn.Linear(2 * M_ + npair + 6 + (d if variant == "cadf3" else 0), 32), nn.GELU(), nn.Linear(32, 1))
        if variant == "tokfuse":  # token-level cross-modal Transformer (MulT/mTAN-style early fusion of native-rate tokens)
            el = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tok_enc = nn.TransformerEncoder(el, 2)
            self.tok_mod = nn.Parameter(torch.randn(len(self.mods), d) * 0.02)
        if variant == "moe":  # mixture of modality experts: a gate routes over present modalities (FuseMoE/Flex-MoE-style)
            self.moe_gate = nn.Sequential(nn.Linear(d * len(self.mods) + len(self.mods), 64), nn.GELU(), nn.Linear(64, len(self.mods)))
        if variant == "relia4":
            self.att_rel = nn.Sequential(nn.Linear(d + 2 * len(self.mods), 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.constant_(self.att_rel[-1].bias, 1.0)
        self.d = d

    def context(self, B, m, N, dev):
        if m == "uwb":
            x, v = B["uwb"], B["uwb_m"]
            li = (v.shape[1] - 1 - torch.argmax(v.flip(1), 1))
            last = x[torch.arange(N, device=dev), li]
            has = (v.sum(1) > 0).float()
            return torch.stack([last[:, 3] * has, last[:, 4] * has], 1)  # n_anchors, LOS (normalised)
        return torch.zeros(N, 2, device=dev)

    def encode(self, B, drop=None):
        """Per-modality summaries and reliability cues. drop: set of modalities to hide (pre-training)."""
        zs, cues = [], []
        N = B[MODS[0]].shape[0]
        dev = B[MODS[0]].device
        for i, m in enumerate(self.mods):
            x, age, v = tokens_from_batch(B, m)
            if drop is not None and m in drop:
                v = v * (~drop[m][:, None]).float()
            z, dens, stale, absent = self.enc[m](x, age, v)
            zs.append(z)
            cues.append((dens, stale, absent))
        return torch.stack(zs, 1), cues

    def forward(self, B, drop=None):
        Z, cues = self.encode(B, drop)
        N, M, D = Z.shape
        dev = Z.device
        alphas, us = [], []
        for i, m in enumerate(self.mods):
            a, u = self.heads[m](Z[:, i])
            alphas.append(a); us.append(u)
        A = torch.stack(alphas, 1); U = torch.stack(us, 1)
        dens = torch.stack([c[0] for c in cues], 1)
        stale = torch.stack([c[1] for c in cues], 1)
        absent = torch.stack([c[2] for c in cues], 1)
        ctx = torch.stack([self.context(B, m, N, dev) for m in self.mods], 1)
        feat = torch.cat([U[..., None].detach() if self.variant == "relia_nodetach" else U[..., None],
                          dens[..., None], torch.log1p(stale)[..., None] / 5, ctx,
                          self.memb[None].expand(N, -1, -1)], -1)
        r = torch.sigmoid(self.rel(feat)).squeeze(-1)
        if self.variant in ("equal", "cadf", "cadf2", "cadf3"):
            r_use = (~absent).float().clamp(min=1e-4)
        elif self.variant in ("relia2", "relia3", "relia4"):  # absent modalities are hard-gated; learned r for present ones
            r = r * (~absent).float()
            r_use = r
        else:
            r_use = r
        if self.variant == "tmc":  # trusted multi-view: Dempster-Shafer combination of modality opinions
            aF = _ds_combine(A)
            return dict(alpha=aF, u=K / aF.sum(-1), alpha_m=A, u_m=U, r=r, absent=absent, Z=Z, h=Z.mean(1), att=None)
        if self.variant == "late":  # late posterior fusion: product of modality posteriors
            logp = torch.log(A / A.sum(-1, keepdim=True)).sum(1)
            pF = torch.softmax(logp, -1)
            return dict(alpha=pF + 1e-6, u=1 - pF.max(-1).values, alpha_m=A, u_m=U, r=r, absent=absent, Z=Z, h=Z.mean(1), att=None)
        if self.variant == "lavg":  # linear opinion pool: average of the present modalities' posteriors
            P = A / A.sum(-1, keepdim=True); w = (~absent).float()[..., None]
            pF = (P * w).sum(1) / w.sum(1).clamp(min=1)
            pF = torch.where(w.sum(1) > 0, pF, P.mean(1))
            return dict(alpha=pF + 1e-6, u=1 - pF.max(-1).values, alpha_m=A, u_m=U, r=r, absent=absent, Z=Z, h=Z.mean(1), att=None)
        if self.variant == "moe":
            pres = (~absent).float()
            g = self.moe_gate(torch.cat([Z.reshape(N, -1), pres], -1)).masked_fill(absent, -1e4)
            w = torch.where(pres.sum(1, keepdim=True) > 0, g.softmax(-1), torch.full_like(g, 1.0 / M))
            pF = (w[..., None] * (A / A.sum(-1, keepdim=True))).sum(1)
            return dict(alpha=pF + 1e-6, u=1 - pF.max(-1).values, alpha_m=A, u_m=U, r=w, absent=absent, Z=Z, h=Z.mean(1), att=None)
        if self.variant == "tokfuse":
            toks = [self.enc[m].last_h + self.tok_mod[i] for i, m in enumerate(self.mods)]
            pads = [self.enc[m].last_pad for m in self.mods]
            x = torch.cat([self.fus_tok.expand(N, -1, -1)] + toks, 1)
            pad = torch.cat([torch.zeros(N, 1, dtype=torch.bool, device=dev)] + pads, 1)
            h = self.tok_enc(x, src_key_padding_mask=pad)[:, 0]
            aF, uF = self.head_F(h)
            return dict(alpha=aF, u=uF, alpha_m=A, u_m=U, r=r, absent=absent, Z=Z, h=h, att=None)
        if self.variant == "concat":
            h = self.concat(Z.reshape(N, -1))
            att = None
        else:
            x = torch.cat([self.fus_tok.expand(N, -1, -1), Z + self.mod_pos], 1)
            beta = F.softplus(self.beta) if self.variant in ("relia2", "relia3", "relia4") else 1.0
            logr = torch.cat([torch.zeros(N, 1, device=dev), beta * torch.log(r_use + 1e-4)], 1)
            for blk in self.fuse:
                x, att = blk(x, logr)
            h = x[:, 0]
        aF, uF = self.head_F(h)
        if self.variant in ("cadf", "cadf2", "cadf3"):
            return self._cadf(aF, A, U, absent, Z, h, att, r)
        if self.variant == "relia2":  # reliability-weighted evidence combination
            aF = aF + (r_use[..., None] * (A - 1)).sum(1) / M
            uF = K / aF.sum(-1)
        if self.variant in ("relia3", "relia4"):  # Shafer discounting of modality opinions by r, then Dempster with the fused opinion
            S = A.sum(-1, keepdim=True)
            b, u = (A - 1) / S, K / S
            rr = r_use[..., None]
            if self.variant == "relia4":  # the attention opinion is itself discounted by a learned, per-window reliability
                rA = torch.sigmoid(self.att_rel(torch.cat([h, U.detach(), (~absent).float()], -1)))
                rr = torch.cat([rA[:, None], rr], 1)
                A = torch.cat([aF[:, None], A], 1)
                S = A.sum(-1, keepdim=True); b, u = (A - 1) / S, K / S
                ud = 1 - rr * (1 - u)
                aF = _ds_combine(rr * b * (K / ud) + 1)
                uF = K / aF.sum(-1)
                return dict(alpha=aF, u=uF, alpha_m=A[:, 1:], u_m=U, r=r, absent=absent, Z=Z, h=h, att=att, rA=rA)
            ud = 1 - rr * (1 - u)
            Ad = rr * b * (K / ud) + 1
            aF = _ds_combine(torch.cat([aF[:, None], Ad], 1))
            uF = K / aF.sum(-1)
        return dict(alpha=aF, u=uF, alpha_m=A, u_m=U, r=r, absent=absent, Z=Z, h=h, att=att)

    def _cadf(self, aA, A, U, absent, Z, h, att, r):
        """Conflict-adaptive fusion: per-window convex combination, in opinion space, of the attention opinion and
        the Dempster combination of modality opinions. The gate sees only label-free evidential statistics."""
        aD, conf_D = _ds_combine(A, return_conflict=True)
        def op(a):
            S = a.sum(-1, keepdim=True); return (a - 1) / S, K / S
        bA, uA = op(aA); bD, uD = op(aD)
        Sm = A.sum(-1, keepdim=True); bm = ((A - 1) / Sm).detach()
        pres = (~absent).float()
        M_ = A.shape[1]; iu = torch.triu_indices(M_, M_, 1, device=A.device)
        Cm = bm.sum(-1)[:, :, None] * bm.sum(-1)[:, None, :] - torch.einsum("nik,njk->nij", bm, bm)
        Cm = Cm * pres[:, :, None] * pres[:, None, :]
        cAD = (bA.sum(-1) * bD.sum(-1) - (bA * bD).sum(-1)).detach()
        g_in = torch.cat([U.detach(), pres, Cm[:, iu[0], iu[1]],
                          torch.stack([conf_D.detach(), cAD, uA.squeeze(-1).detach(), uD.squeeze(-1).detach(),
                                       pres.mean(1), (Cm.sum((1, 2)) / (pres.sum(1) ** 2).clamp(min=1))], 1)], -1)
        if self.variant == "cadf3":
            g_in = torch.cat([g_in, h.detach()], -1)
        g = torch.sigmoid(self.gate(g_in))  # (N,1): weight of the attention branch
        b = g * bA + (1 - g) * bD; u = g * uA + (1 - g) * uD
        aF = b * (K / u.clamp(min=1e-6)) + 1
        return dict(alpha=aF, u=K / aF.sum(-1), alpha_m=A, u_m=U, r=r, absent=absent, Z=Z, h=h, att=att,
                    aA=aA, aD=aD, g=g.squeeze(-1), confD=conf_D, g_in=g_in)


def _ds_combine(A, return_conflict=False):
    """Reduced Dempster's rule over modalities (Han et al., TMC). A: (N, M, K) Dirichlet params."""
    S = A.sum(-1, keepdim=True)
    b, u = (A - 1) / S, K / S
    bF, uF = b[:, 0], u[:, 0]
    logc = torch.zeros(A.shape[0], device=A.device)
    for i in range(1, A.shape[1]):
        b2, u2 = b[:, i], u[:, i]
        C = (bF.sum(-1, keepdim=True) * b2.sum(-1, keepdim=True)) - (bF * b2).sum(-1, keepdim=True)
        den = (1 - C).clamp(min=1e-6)
        logc = logc - torch.log(den.squeeze(-1))
        bF = (bF * b2 + bF * u2 + b2 * uF) / den
        uF = (uF * u2) / den
    SF = K / uF.clamp(min=1e-6)
    if return_conflict:
        return bF * SF + 1, logc
    return bF * SF + 1


# --------------------------------------------------------------------------- losses


def edl_loss(alpha, y, epoch_frac, w=None):
    """Evidential log-likelihood (type-II ML, Sensoy et al. eq. 4 'log' variant) + annealed KL."""
    yo = F.one_hot(y, K).float()
    S = alpha.sum(-1, keepdim=True)
    nll = (yo * (torch.log(S) - torch.log(alpha))).sum(-1)
    at = yo + (1 - yo) * alpha
    kl = _kl_dir(at)
    l = nll + min(1.0, epoch_frac) * 0.1 * kl
    if w is not None:
        l = l * w[y]
    return l.mean()


def _kl_dir(a):
    S = a.sum(-1, keepdim=True)
    k = a.shape[-1]
    t1 = torch.lgamma(S).squeeze(-1) - math.lgamma(k) - torch.lgamma(a).sum(-1)
    t2 = ((a - 1) * (torch.digamma(a) - torch.digamma(S))).sum(-1)
    return t1 + t2


def ce_from_alpha(alpha, y, w=None):
    return F.cross_entropy(torch.log(alpha), y, weight=w)

