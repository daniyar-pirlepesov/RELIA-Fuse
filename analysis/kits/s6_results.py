"""Step 6c: Arm20 results against PREREGISTRATION_6_arm20.md.
Per held-out animal: macro-F1 averaged over the seeds available for that operator; gap = TMC rule - Equal-Att; cluster-bootstrap
95% CI over animals (5000 resamples, as syn_ci.py). Writes kits/arm20/arm20_kits.csv (rows in syn_ci.csv format) and kits/arm20_results.md."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

V = RELIA_ROOT + r"\kits"
SY = pd.read_csv(os.path.join(V, "arm20", "synergy_arm20.csv"))
rng = np.random.default_rng(0); B = 5000
OPS = ["tmc", "equal", "lavg", "relia3", "concat"]
NM = {"tmc": "TMC rule", "equal": "Equal-Att", "lavg": "LAvg", "relia3": "RELIA-Fuse-H", "concat": "Concat"}


def unit(sub, v):
    o = {}
    for f in glob.glob(os.path.join(V, "fusion", "runs_" + sub, f"{v}_lf1.0_f*_s*", "summary.json")):
        j = json.load(open(f)); o.setdefault(j["fold"], {})[j["seed"]] = j["test_f1"]
    return o


def boot(x):
    idx = rng.integers(0, len(x), (B, len(x))); m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


rows, L = [], ["# Arm20 (third cattle farm) results, step 6\n",
               "Pre-registration: PREREGISTRATION_6_arm20.md (2026-12-14 09:28 KST, before training). Arm20 tests the combination-rule "
               "theory only (per-window features, one token per sensor): no native-rate encoding, no corruption scenarios.\n"]
for _, s in SY.iterrows():
    sub = "a20c" if s.ds == "arm20c" else "a20e"
    U = {v: unit(sub, v) for v in OPS}
    n = s.animals
    def per(v):
        return np.array([np.mean(list(U[v][f].values())) for f in range(n)]) if len(U[v]) == n else None
    P = {v: per(v) for v in OPS}
    seeds = {v: (min(len(U[v][f]) for f in range(n)) if P[v] is not None else 0) for v in OPS}
    gap = P["tmc"] - P["equal"]; glo, ghi = boot(gap)
    dl = P["tmc"] - P["lavg"]; llo, lhi = boot(dl)
    rows.append(dict(ds=s.ds, kit=s.kit, round=6, syn=s.syn, syn_lo=s.syn_lo, syn_hi=s.syn_hi, gap=gap.mean(), gap_lo=glo, gap_hi=ghi,
                     seeds=min(seeds["tmc"], seeds["equal"]), tmc=P["tmc"].mean(), equal=P["equal"].mean(), lavg=P["lavg"].mean(),
                     ind=s.ind, rule3=("Dempster" if s.syn_hi < 0 else "attention" if s.syn_lo > 0 else "undecided"),
                     better="Dempster" if gap.mean() > 0 else "attention", gap_sig=(glo > 0) or (ghi < 0)))
    L += [f"## {s.ds}: {s.kit} ({n} animals)\n", "| Operator | Seeds | Macro-F1 (mean over animals) | SD over animals |", "|---|---|---|---|"]
    for v in OPS:
        if P[v] is not None:
            L.append(f"| {NM[v]} | {seeds[v]} | {P[v].mean():.3f} | {P[v].std(ddof=1):.3f} |")
    L.append(f"| GBM on all features (from the Syn computation) | 1 | {s.F_joint:.3f} | -- |")
    pw = wilcoxon(gap).pvalue if np.any(gap != 0) else 1.0
    L += ["", f"* Pre-registered: Syn = {s.syn:+.3f} [{s.syn_lo:+.3f}, {s.syn_hi:+.3f}] -> attention predicted. Observed gap (TMC - Equal-Att) = "
          f"{gap.mean():+.3f} [{glo:+.3f}, {ghi:+.3f}], attention better on {int((gap < 0).sum())}/{n} animals, Wilcoxon p = {pw:.3f}. "
          f"**Prediction 1 {'HELD' if gap.mean() < 0 else 'FAILED'}**" + ("" if (glo > 0) or (ghi < 0) else " (CI covers zero)") + ".",
          f"* Pre-registered: Ind = {s.ind:+.3f} -> product (TMC) beats LAvg. Observed TMC - LAvg = {dl.mean():+.3f} [{llo:+.3f}, {lhi:+.3f}]. "
          f"**Prediction 2 {'HELD' if dl.mean() > 0 else 'FAILED'}**" + ("" if (llo > 0) or (lhi < 0) else " (CI covers zero)") + ".",
          f"* Per-animal gaps: {', '.join(f'{x:+.3f}' for x in gap)}.", ""]
pd.DataFrame(rows).to_csv(os.path.join(V, "arm20", "arm20_kits.csv"), index=False)
open(os.path.join(V, "arm20_results.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
