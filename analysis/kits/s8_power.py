"""Step 8 (a, b): power and sample size. (c), the cow-subsampling curve, is in s8c_*.py and appended to power.md.
(a) kit-level test: number of kits for 80% power to detect Spearman -0.6 (alpha 0.05), power with the actual number of
    cattle kits (Monte Carlo, bivariate normal with Pearson r = 2 sin(pi*rho_s/6), which gives Spearman rho_s).
(b) per-kit gap: paired t-test power with 6, 8, 10 animals for the observed between-cow SD of the per-cow gap, and the
    minimum detectable gap (80% power, two-sided alpha 0.05)."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata, t as tdist, nct

rng = np.random.default_rng(0)
L = ["# Power and sample size (step 8)\n"]


def power_spearman(n, rho_s, alpha=0.05, sims=20000, one_sided=True):
    r = 2 * np.sin(np.pi * rho_s / 6)
    cov = [[1, r], [r, 1]]
    # null distribution of Spearman by permutation-free t approximation is poor for small n: use simulated null
    null = np.empty(sims); alt = np.empty(sims)
    for i in range(sims):
        x = rng.standard_normal(n); y = rng.standard_normal(n)
        null[i] = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
        z = rng.multivariate_normal([0, 0], cov, n)
        alt[i] = np.corrcoef(rankdata(z[:, 0]), rankdata(z[:, 1]))[0, 1]
    if one_sided:
        crit = np.quantile(null, alpha)
        return float((alt <= crit).mean())
    lo, hi = np.quantile(null, [alpha / 2, 1 - alpha / 2])
    return float(((alt <= lo) | (alt >= hi)).mean())


L.append("## (a) Kit-level rank correlation\n")
L.append("Power to detect a Spearman correlation of -0.6 at alpha 0.05 (Monte Carlo, 20,000 simulations per n):\n")
L.append("| Kits | Power, one-sided (direction pre-registered) | Power, two-sided |")
L.append("|---|---|---|")
res = {}
for n in (6, 9, 10, 12, 15, 17, 18, 20, 25, 30):
    p1, p2 = power_spearman(n, -0.6), power_spearman(n, -0.6, one_sided=False)
    res[n] = (p1, p2)
    L.append(f"| {n} | {p1:.2f} | {p2:.2f} |")
n80_1 = min([n for n in res if res[n][0] >= 0.8], default=None); n80_2 = min([n for n in res if res[n][1] >= 0.8], default=None)
L.append(f"\nSmallest tabulated n with >= 80% power: {n80_1} kits (one-sided), {n80_2} kits (two-sided). "
         f"The 15 cattle kits give {res[15][0]:.2f} (one-sided) / {res[15][1]:.2f} (two-sided). Within one farm (6 or 9 kits) the power is "
         f"{res[6][0]:.2f} and {res[9][0]:.2f} (one-sided), so the non-significant within-farm correlations are expected even if the "
         f"true correlation were -0.6.\n")
for rs in (-0.4, -0.5, -0.68):
    L.append(f"* For a true Spearman of {rs}: power with 15 kits = {power_spearman(15, rs):.2f} (one-sided).")
L.append("")

# (b) per-cow gap SD, cattle kits
ROOT = RELIA_ROOT + r"\IF_fusion"
FULL = {"mmcows": "imu,head,baro,uwb,ntemp,ankle,cbt,thi", "ufro": "bacc,bgyr,bori,macc,mgyr,mmag"}


def unit(ds, v, kit):
    rd = "runs" if ds == "mmcows" else "runs_uf"
    kt = "" if kit == FULL[ds] else "_K" + kit.replace(",", "-")
    o = {}
    for f in glob.glob(os.path.join(ROOT, rd, f"{v}{kt}_lf1.0_f*_s*", "summary.json")):
        if "_smoke" in f:
            continue
        j = json.load(open(f)); o.setdefault(j["fold"], []).append(j["test_f1"])
    return {k: np.mean(x) for k, x in o.items()}


K = pd.read_csv(os.path.join(ROOT, "results_red", "syn_ci.csv")); K = K[K.ds.isin(["mmcows", "ufro"])]
rows = []
for _, r in K.iterrows():
    T, E = unit(r.ds, "tmc", r.kit), unit(r.ds, "equal", r.kit)
    d = np.array([T[k] - E[k] for k in sorted(set(T) & set(E))])
    rows.append(dict(ds=r.ds, kit=r.kit, n=len(d), gap=d.mean(), sd=d.std(ddof=1), seeds=int(r.seeds)))
G = pd.DataFrame(rows)


def power_t(delta, sd, n, alpha=0.05):
    df = n - 1; nc = delta / (sd / np.sqrt(n)); c = tdist.ppf(1 - alpha / 2, df)
    return float(1 - nct.cdf(c, df, nc) + nct.cdf(-c, df, nc))


def mdd(sd, n, alpha=0.05, power=0.8):
    lo, hi = 0.0, 5 * sd
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if power_t(m, sd, n, alpha) < power else (lo, m)
    return hi


L.append("## (b) Per-kit gap: between-cow variability, power and minimum detectable gap\n")
L.append("SD = standard deviation over held-out cows of the per-cow gap (TMC rule - Equal-Att, seed-averaged where available). "
         "Paired t-test, two-sided alpha 0.05.\n")
L.append("| Farm | Kit | Seeds | Gap | SD over cows | Power at observed gap, n=6 / 8 / 10 | Min. detectable gap (80%), n=6 / 8 / 10 |")
L.append("|---|---|---|---|---|---|---|")
for r in G.itertuples():
    pw = " / ".join(f"{power_t(abs(r.gap), r.sd, n):.2f}" for n in (6, 8, 10))
    md = " / ".join(f"{mdd(r.sd, n):.3f}" for n in (6, 8, 10))
    L.append(f"| {r.ds} | {r.kit} | {r.seeds} | {r.gap:+.3f} | {r.sd:.3f} | {pw} | {md} |")
for ds in ("mmcows", "ufro"):
    sd = G[G.ds == ds].sd.median()
    L.append(f"\n* {ds}: median SD {sd:.3f}; minimum detectable gap with 6 / 8 / 10 cows = "
             + " / ".join(f"{mdd(sd, n):.3f}" for n in (6, 8, 10)) + f"; median |gap| = {G[G.ds == ds].gap.abs().median():.3f}.")
L.append(f"* Cows needed for 80% power at the median |gap| and median SD of each farm: " + "; ".join(
    f"{ds} {next((n for n in range(3, 400) if power_t(G[G.ds == ds].gap.abs().median(), G[G.ds == ds].sd.median(), n) >= 0.8), '>400')}"
    for ds in ("mmcows", "ufro")) + ".")
G.to_csv(RELIA_ROOT + r"\kits\power_gap_sd.csv", index=False)
open(RELIA_ROOT + r"\kits\power.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
