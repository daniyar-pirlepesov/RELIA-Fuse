"""Self-supervised cross-modal pre-training (manuscript 3.6).

L = 1 - cos(pred(h_{\\m}, e_m), sg(zbar_m))  +  lambda_c * InfoNCE(h(t), h(t+5s))
h_{\\m}: fused token of the online network with modality m hidden;
zbar_m: modality summary from an EMA copy of the network on the full input.
The labelled day (25 July) is never used. Saves runs/pretrain/model.pt
"""
import os, copy, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from paths import ROOT
from model import ReliaFuse, MODS
from augment import augment

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--lam_c", type=float, default=0.5)
ap.add_argument("--ema", type=float, default=0.996)
a = ap.parse_args()
torch.manual_seed(0); np.random.seed(0)
dev = "cuda"

Z = np.load(os.path.join(ROOT, "data", "windows", "unlabelled_pairs.npz"))
keys = [k[2:] for k in Z.files if k.startswith("a_")]
TA = {k: torch.from_numpy(Z["a_" + k]) for k in keys}
TB = {k: torch.from_numpy(Z["b_" + k]) for k in keys}
N = TA["imu"].shape[0]
print("pairs", N, flush=True)


def get(T, ix):
    return {k: (v[ix].float() if v.dtype == torch.float16 else v[ix]).to(dev) for k, v in T.items()}


net = ReliaFuse(variant="relia").to(dev)
tgt = copy.deepcopy(net).eval()
for p in tgt.parameters():
    p.requires_grad_(False)
d = net.d
pred = nn.Sequential(nn.Linear(d + len(MODS), 2 * d), nn.GELU(), nn.Linear(2 * d, d)).to(dev)
proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 32)).to(dev)
params = list(net.parameters()) + list(pred.parameters()) + list(proj.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
steps = a.epochs * (N // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
t0 = time.time()
step = 0
for ep in range(a.epochs):
    perm = np.random.permutation(N)
    tm, tc, skipped = 0, 0, 0
    for s in range(0, N - a.bs + 1, a.bs):
        ix = perm[s:s + a.bs]
        Ba, Bb = get(TA, ix), get(TB, ix)
        with torch.no_grad():
            zt = tgt(Ba)["Z"]  # (n, M, d) full-input modality summaries
        # choose one present modality per sample to hide
        pres = torch.stack([(Ba[m + "_m"].sum(1) > 0) for m in MODS], 1).float()
        mi = torch.multinomial(pres + 1e-6, 1).squeeze(1)
        drop = {m: (mi == i) for i, m in enumerate(MODS)}
        Ba_aug = augment({k: v.clone() for k, v in Ba.items()}, p_none=0.5)
        oa = net(Ba_aug, drop=drop)
        q = pred(torch.cat([oa["h"], F.one_hot(mi, len(MODS)).float()], 1))
        target = zt[torch.arange(len(mi), device=dev), mi]
        Lm = (1 - F.cosine_similarity(q, target, dim=-1)).mean()
        ob = net(augment({k: v.clone() for k, v in Bb.items()}, p_none=0.5))
        pa, pb = F.normalize(proj(oa["h"]), dim=-1), F.normalize(proj(ob["h"]), dim=-1)
        logits = pa @ pb.T / 0.1
        lab = torch.arange(len(ix), device=dev)
        Lc = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
        L = Lm + a.lam_c * Lc
        opt.zero_grad()
        if not torch.isfinite(L):
            skipped += 1; sched.step(); step += 1; continue
        L.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn):
            skipped += 1; opt.zero_grad(); sched.step(); step += 1; continue
        opt.step(); sched.step(); step += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), net.parameters()):
                pt.mul_(a.ema).add_(po.detach(), alpha=1 - a.ema)
        tm += Lm.item(); tc += Lc.item()
    nb = N // a.bs
    print(dict(ep=ep, L_mask=round(tm / nb, 4), L_nce=round(tc / nb, 4), skipped=skipped), round(time.time() - t0), "s", flush=True)
    od = os.path.join(ROOT, "runs", "pretrain")
    os.makedirs(od, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(od, "model.pt"))
print("done")

