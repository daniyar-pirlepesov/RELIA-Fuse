"""Leave-one-cow-out training of RELIA-Fuse and its neural baselines/ablations.

usage: python train.py --variant relia --fold 0 [--epochs 20] [--seed 0] [--pretrained path] [--label_frac 1.0]
variants:
  relia     full RELIA-Fuse
  equal     masked Transformer, modality-dropout training, no reliability (baseline / ablation)
  concat    concatenate modality summaries + MLP (early-fusion baseline on the same encoders)
  softmax   RELIA-Fuse with softmax heads instead of evidential (ablation)
  noaug     RELIA-Fuse trained without missingness augmentation (ablation)
  norelsup  RELIA-Fuse without the reliability BCE supervision (ablation)
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import f1_score
from paths import ROOT
from metrics import macro_f1
from model import ReliaFuse, edl_loss, ce_from_alpha, MODS, K
from model import DS, SUB, RUNS_DIR, KEEP
if DS == "pamap2":
    from p2_augment import augment
elif DS in ("arm20c", "arm20e"):  
    from a20_augment import augment
elif DS in ("mhealth", "dsads", "wisdm", "ufro"):
    from hf_augment import augment
else:
    from augment import augment

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="relia")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--lam1", type=float, default=0.3)
ap.add_argument("--lam2", type=float, default=0.3)
ap.add_argument("--label_frac", type=float, default=1.0)
ap.add_argument("--pretrained", default="")
ap.add_argument("--tag", default="")
# options for nested selection (nested_train.py) and the strict-label set (label_audit.py); defaults keep the standard protocol
ap.add_argument("--windows", default="", help="window file, or folder with one .npy per field (default: clean labelled windows)")
ap.add_argument("--keep", default="", help=".npy boolean over windows; windows outside are dropped everywhere")
ap.add_argument("--train_cows", default="", help="comma list; with --val_cow/--test_cow overrides the fold rule")
ap.add_argument("--val_cow", type=int, default=-1)
ap.add_argument("--test_cow", type=int, default=-1)
ap.add_argument("--out", default="", help="run directory (default runs/<name>)")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda"

WPATH = os.path.join(ROOT, "data", SUB, "windows.npz") if SUB else (a.windows or os.path.join(ROOT, "data", "windows", "labelled_s10.npz"))
if os.path.isdir(WPATH):  # nested selection: one .npy per field
    W = {f[:-4]: np.load(os.path.join(WPATH, f)) for f in os.listdir(WPATH) if f.endswith(".npy")}
else:
    W = dict(np.load(WPATH))
if a.keep:
    kp = np.load(a.keep)
    W = {k: v[kp] for k, v in W.items()}
cow = W["cow"]
NG = int(cow.max()) + 1
te_c, va_c = a.fold, (a.fold + 1) % NG
tr = np.where((cow != te_c) & (cow != va_c))[0]
if a.train_cows:
    te_c, va_c = a.test_cow, a.val_cow
    tr_list = [int(c) for c in a.train_cows.split(",")]
    tr = np.where(np.isin(cow, tr_list))[0]
    assert te_c not in tr_list and va_c not in tr_list
if a.label_frac < 1:  # contiguous time blocks per cow, so the subset is realistic
    rng = np.random.default_rng(a.seed)
    keep = []
    for c in np.unique(cow[tr]):
        ix = tr[cow[tr] == c]
        n = int(len(ix) * a.label_frac)
        s = rng.integers(0, len(ix) - n + 1)
        keep.append(ix[s:s + n])
    tr = np.concatenate(keep)
va, te = np.where(cow == va_c)[0], np.where(cow == te_c)[0]
T = {k: torch.from_numpy(v) for k, v in W.items()}


def batch(ix):
    B = {k: v[ix].to(dev, non_blocking=True) for k, v in T.items()}
    B["y"] = B["y"].long()
    return B


from baselines import make, GRID
net = make(a.variant).to(dev)
if a.pretrained:
    sd = torch.load(a.pretrained, map_location=dev)
    missing = net.load_state_dict(sd, strict=False)
    print("loaded pretrained; missing keys:", len(missing.missing_keys))
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
steps = a.epochs * (len(tr) // a.bs + 1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
cnt = np.bincount(W["y"][tr], minlength=K).astype(np.float32)
w = torch.tensor((cnt.sum() / (K * np.maximum(cnt, 1))) ** 0.5, device=dev)


def loss_fn(out, y, frac):
    if a.variant in GRID:
        return F.cross_entropy(out["logits"], y, weight=w) + out.get("aux", 0.0)
    if a.variant in ("softmax", "late", "lavg", "moe"):
        L = ce_from_alpha(out["alpha"], y, w) + a.lam1 * sum(ce_from_alpha(out["alpha_m"][:, i], y, w) for i in range(out["alpha_m"].shape[1]))
    else:
        L = edl_loss(out["alpha"], y, frac, w) + a.lam1 * sum(edl_loss(out["alpha_m"][:, i], y, frac, w) for i in range(out["alpha_m"].shape[1]))
    if a.variant in ("relia", "softmax", "noaug", "relia2", "relia3", "relia4"):
        correct = (out["alpha_m"].argmax(-1) == y[:, None]).float().detach()
        if a.variant in ("relia2", "relia3", "relia4"):
            correct = correct * (~out["absent"]).float()
        L = L + a.lam2 * F.binary_cross_entropy(out["r"].clamp(1e-4, 1 - 1e-4), correct)
    if a.variant in ("cadf2", "cadf3"):  # gate target only where the branches disagree: which one is right
        L = L + edl_loss(out["aA"], y, frac, w) + edl_loss(out["aD"], y, frac, w)
        cA = (out["aA"].argmax(-1) == y); cD = (out["aD"].argmax(-1) == y)
        msk = (cA != cD).float().detach()
        bce = F.binary_cross_entropy(out["g"].clamp(1e-4, 1 - 1e-4), cA.float().detach(), reduction="none")
        L = L + a.lam2 * (bce * msk).sum() / msk.sum().clamp(min=1)
    if a.variant == "cadf":  # train both branches fully; supervise the gate with which branch is more right
        L = L + edl_loss(out["aA"], y, frac, w) + edl_loss(out["aD"], y, frac, w)
        pA = (out["aA"] / out["aA"].sum(-1, keepdim=True)).gather(1, y[:, None]).squeeze(1)
        pD = (out["aD"] / out["aD"].sum(-1, keepdim=True)).gather(1, y[:, None]).squeeze(1)
        tgt = (pA > pD).float().detach()
        L = L + a.lam2 * F.binary_cross_entropy(out["g"].clamp(1e-4, 1 - 1e-4), tgt)
    return L


@torch.no_grad()
def predict(ix, Wd=None):
    net.eval()
    src = T if Wd is None else Wd
    P, U, R = [], [], []
    for s in range(0, len(ix), 1024):
        B = {k: v[ix[s:s + 1024]].to(dev) for k, v in src.items()}
        o = net(B)
        P.append((o["alpha"] / o["alpha"].sum(-1, keepdim=True)).cpu()); U.append(o["u"].cpu()); R.append(o["r"].cpu())
    net.train()
    return torch.cat(P).numpy(), torch.cat(U).numpy(), torch.cat(R).numpy()


best, best_state, log = -1, None, []
step = 0
t0 = time.time()
for ep in range(a.epochs):
    perm = np.random.permutation(tr)
    tot = 0
    for s in range(0, len(perm), a.bs):
        B = batch(perm[s:s + a.bs])
        if a.variant != "noaug":
            B = augment(B)
        out = net(B)
        L = loss_fn(out, B["y"], step / steps * 2)
        opt.zero_grad(); L.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        tot += L.item()
    p, _, _ = predict(va)
    f1 = macro_f1(W["y"][va], p.argmax(1))
    log.append(dict(ep=ep, loss=tot / (len(perm) / a.bs), val_f1=float(f1)))
    print(log[-1], round(time.time() - t0), "s", flush=True)
    if f1 > best:
        best, best_state = f1, {k: v.detach().clone() for k, v in net.state_dict().items()}

net.load_state_dict(best_state)
p, u, r = predict(te)
f1 = macro_f1(W["y"][te], p.argmax(1))
ktag = "" if KEEP == MODS else "_K" + "-".join(KEEP)
name = f"{a.variant}{a.tag}{ktag}_lf{a.label_frac}_f{a.fold}_s{a.seed}"
od = a.out or os.path.join(ROOT, RUNS_DIR, name)
os.makedirs(od, exist_ok=True)
torch.save(best_state, os.path.join(od, "model.pt"))
np.savez(os.path.join(od, "test_clean.npz"), p=p, u=u, r=r, y=W["y"][te], end=W["end"][te])
extra = {}
if a.variant == "grud":  # log the learned input-decay parameters
    extra = dict(grud_gx=net.gx.detach().cpu().tolist(), grud_bx=net.bx.detach().cpu().tolist())
if a.variant == "brits":
    extra = dict(brits_f_gx=net.f.gx.detach().cpu().tolist(), brits_b_gx=net.b.gx.detach().cpu().tolist())
json.dump(dict(vars(a), test_f1=float(f1), val_best=float(best), log=log, train_cows=sorted(set(cow[tr].tolist())),
               val_cow=int(va_c), test_cow=int(te_c), n_train=int(len(tr)), seconds=round(time.time() - t0, 1), **extra),
          open(os.path.join(od, "summary.json"), "w"), indent=1)
print("TEST macro-F1", round(f1, 4), "| val", round(best, 4))






