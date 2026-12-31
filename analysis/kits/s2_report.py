import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import pandas as pd, numpy as np
A = pd.read_csv(RELIA_ROOT + r"\kits\synergy_ablation.csv")
NM = {"Syn_F1_GBM": "(a) Syn, macro-F1, GBM [paper]", "Syn_LL_GBM": "(b) Syn, log-loss, GBM (= excess log-loss of product vs joint)",
      "Syn_LL_GBM_pc": "(b') as (b), product / pi^(M-1)", "Syn_F1_LR": "(c) Syn, macro-F1, logistic regression",
      "Syn_LL_LR": "(c') Syn, log-loss, logistic regression", "M": "(d) number of modalities M", "rho": "(e) mean single F1 / joint F1 (failed pre-reg. index)",
      "best_single": "(f) best single-modality F1", "C": "(f') joint F1 - best single F1", "redundancy": "(g) redundancy (pairwise agreement)",
      "rate_div": "(h) rate diversity log10(max/min period)"}
f = lambda x, d=2: "--" if pd.isna(x) else f"{x:+.{d}f}"
L = ["# Synergy-index ablation (step 2)\n",
     "Outcome: seed-averaged TMC-rule minus Equal-Att gap of the 51 kits (results_red/syn_ci.csv). Spearman rho (p). Sign rule: "
     "Dempster iff predictor < 0 (only for synergy-type predictors). LODO: threshold and direction fitted on the other datasets (6 datasets; "
     "for cattle-only LODO, fitted on the other farm), mean shortfall against the better operator on the held-out dataset.\n",
     "| Predictor | rho all 51 | rho cattle 15 | rho human 36 | rho predicted 35 (20 pre-reg. + 15 blind) | Sign right all / cattle / human / predicted | Shortfall, zero threshold, all / cattle | LODO shortfall all | LODO shortfall cattle |",
     "|---|---|---|---|---|---|---|---|---|"]
for r in A.itertuples():
    sg = "--" if pd.isna(r.sign_all) else f"{int(r.sign_all)} / {int(r.sign_cattle)} / {int(r.sign_human)} / {int(r.sign_predicted)}"
    s0 = "--" if pd.isna(r.shortfall0_all) else f"{r.shortfall0_all:.4f} / {r.shortfall0_cattle:.4f}"
    L.append(f"| {NM[r.predictor]} | {f(r.rho_all)} ({r.p_all:.3f}) | {f(r.rho_cattle)} ({r.p_cattle:.3f}) | {f(r.rho_human)} ({r.p_human:.3f}) | "
             f"{f(r.rho_predicted)} ({r.p_predicted:.3f}) | {sg} | {s0} | {r.lodo_shortfall_all:.4f} | {r.lodo_shortfall_cattle:.4f} |")
L += ["", f"References: always Dempster shortfall {A.ref_always_D_all[0]:.4f} (all) / 0.0087 (cattle); always attention {A.ref_always_A_all[0]:.4f} / 0.0240.", ""]
open(RELIA_ROOT + r"\kits\synergy_ablation.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
