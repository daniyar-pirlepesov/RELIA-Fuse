"""write pid_vs_syn.md from pid_kits.csv."""
import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, RELIA_ROOT + r"\kits")
from s2_ablation import shortfall, lodo

DIR_PID = RELIA_ROOT + r"\pid"
R = pd.read_csv(os.path.join(DIR_PID, "pid_kits.csv"))
R["ds_orig"] = R.ds
R["pid_synfrac_pair"] = R.pid_syn_pair / R.pid_I_pair; R["pid_synfrac_bo"] = R.pid_syn_bo / R.pid_I_bo
PRED = [("syn_ours", "Syn (ours, F1-based)", "zero"),
        ("pid_syn_pair", "PID synergy, mean over modality pairs", "median"),
        ("pid_syn_bo", "PID synergy, best single vs GBM(others)", "median"),
        ("pid_red_pair", "PID redundancy, pairs", "median"),
        ("pid_red_bo", "PID redundancy, best vs others", "median"),
        ("pid_synmred_pair", "PID synergy - redundancy, pairs", "zero"),
        ("pid_synmred_bo", "PID synergy - redundancy, best vs others", "zero"),
        ("pid_synfrac_pair", "PID synergy / I(Y;X1,X2), pairs", "median"),
        ("pid_synfrac_bo", "PID synergy / I, best vs others", "median"),
        ("tc_mm", "TC(X|Y), Miller-Madow", "median"),
        ("tc_plugin", "TC(X|Y), plug-in", "median")]
L = ["# PID synergy and conditional total correlation vs our synergy index\n",
     "Sources = argmax class of the cached out-of-group single-modality HistGBM posteriors (the posteriors Syn uses); target = activity label; "
     "distributions pooled over all held-out windows of the dataset. PID = BROJA (Bertschinger et al. 2014; the PID used by Liang et al. 2023), "
     "solved exactly with our own convex solver (entropic mirror descent with per-label Sinkhorn projection; no external package; reproduces "
     "XOR syn = 1, AND syn = 0.5 / red = 0.311, RDN red = 1 bit; two different starts agree to 3e-8 bits; converged to 1e-5 bits on the largest K = 19 problem). "
     "For M > 2 we report both (a) the mean pairwise PID over all modality pairs and (b) the PID with source 1 = best single modality "
     "(highest out-of-group F1) and source 2 = argmax of a HistGBM fitted on all other modalities jointly (same settings, leave-one-group-out). "
     "For M = 2, (a) = (b). TC(X1..XM | Y) on the M discretised predictions, plug-in and Miller-Madow (per label cell). All in bits. "
     "Gap = Dempster (TMC rule) - Equal-Att macro-F1 (UFRO 3 seeds).\n",
     "Rule direction (fixed by hypothesis, not fitted): higher synergy / redundancy / TC -> attention. 'zero' rule: attention iff x > 0 (our Syn, PID syn - red); "
     "'median' rule: attention iff x > the domain median (PID synergy and TC are non-negative, so a zero threshold is meaningless). "
     "LODO = threshold and direction fitted on the other farms (cattle: MmCows, UFRO, Arm20) or datasets (all), as in Table 3.\n"]
for dn, S in (("Cattle (17 kits)", R[R.cattle]), ("Human (36 kits)", R[~R.cattle]), ("All (53 kits)", R)):
    S = S.reset_index(drop=True).copy()
    S["ds"] = S.farm if "Cattle" in dn else (S.farm if "All" in dn else S.ds_orig)
    L += [f"## {dn}\n", "| Predictor | Spearman with gap (p) | Spearman with our Syn | Rule | Sign rule right | Rule shortfall | LODO shortfall |", "|---|---|---|---|---|---|---|"]
    for c, nm, rule in PRED:
        x = S[c]; rho, p = spearmanr(x, S.gap); rs = spearmanr(x, S.syn_ours)[0]
        att = x > (0 if rule == "zero" else x.median())
        if c == "syn_ours":
            att = x > 0
        L.append(f"| {nm} | {rho:+.2f} ({p:.2g}) | {rs:+.2f} | {rule} | {int((att == (S.gap < 0)).sum())} | {shortfall(S, ~att):.4f} | {lodo(S, x):.4f} |")
    L.append(f"| always Dempster | | | | {int((S.gap > 0).sum())} | {shortfall(S, np.ones(len(S), bool)):.4f} | |")
    L.append(f"| always attention | | | | {int((S.gap < 0).sum())} | {shortfall(S, np.zeros(len(S), bool)):.4f} | |")
    L.append("")
L += ["## Magnitudes (bits; median [min, max] over kits)\n", "| Domain | PID I(Y; X1,X2) pairs | PID synergy pairs | PID redundancy pairs | PID synergy best-vs-others | TC Miller-Madow |", "|---|---|---|---|---|---|"]
f = lambda v: f"{v.median():.3f} [{v.min():.3f}, {v.max():.3f}]"
for dn, S in (("cattle", R[R.cattle]), ("human", R[~R.cattle])):
    L.append(f"| {dn} | {f(S.pid_I_pair)} | {f(S.pid_syn_pair)} | {f(S.pid_red_pair)} | {f(S.pid_syn_bo)} | {f(S.tc_mm)} |")
L += ["", "## CPU time per kit (seconds, i7-10700, one core per PID problem)\n",
      f"PID (all pairs + best-vs-others): median {R.pid_cpu_s.median():.1f} s, max {R.pid_cpu_s.max():.1f} s; TC: median {R.tc_cpu_s.median():.2f} s; "
      f"extra GBM on 'all other modalities' (M > 2 kits that were not cached): median {R[R.others_gbm_cpu_s > 0].others_gbm_cpu_s.median():.0f} s, "
      f"max {R.others_gbm_cpu_s.max():.0f} s. These come on top of the single-modality GBM posteriors that Syn already needs; Syn itself adds only one joint GBM "
      "(kits/cost.md: 3-15 min per kit including the single-modality models).", "",
      "## Per kit\n", "| Kit | M | our Syn | gap | PID syn pairs | PID red pairs | PID syn best-vs-others (best) | TC MM |", "|---|---|---|---|---|---|---|---|"]
for r in R.itertuples():
    L.append(f"| {r.ds_orig} {r.kit} | {r.M} | {r.syn_ours:+.3f} | {r.gap:+.3f} | {r.pid_syn_pair:.3f} | {r.pid_red_pair:.3f} | {r.pid_syn_bo:.3f} ({r.best if isinstance(r.best, str) else ''}) | {r.tc_mm:.3f} |")
open(os.path.join(DIR_PID, "pid_vs_syn.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:60]))

