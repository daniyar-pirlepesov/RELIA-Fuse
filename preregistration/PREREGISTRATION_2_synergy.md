# Pre-registration 2: confirmatory test of the synergy index

Written 2026-12-11 09:58 KST. The eight kits below have never been used to train any fusion model; no TMC or
Equal-Att result exists for them at the time of writing.

## Background
The first pre-registered index (rho, PREREGISTRATION.md) failed. After that failure we derived a new index from
Proposition 1 of the manuscript (Dempster combination of calibrated opinions = Bayes posterior under conditional
independence of modalities) and found, on the 16 kits already run (exploratory), Spearman -0.74 between synergy and
Delta. This file tests it on new kits.

## Index (unchanged from synergy.py, no tuned parameters)
Syn(S) = F(joint HistGBM on all features of S) - F(product of single-modality HistGBM posteriors), both
leave-one-group-out macro-F1.

## Outcome
Delta(S) = clean macro-F1 of TMC (Dempster combination) minus Equal-Att, same encoders and protocol as before, seed 0,
mean over held-out groups.

## Predictions
1. Sign rule: Delta > 0 (Dempster wins) when Syn < 0, Delta < 0 (attention wins) when Syn > 0.
2. Spearman correlation between Syn and Delta over the 8 kits is negative.

| Dataset | Kit | Syn | Predicted winner |
|---|---|---|---|
| MHEALTH | chest,ankle | -0.029 | Dempster |
| MHEALTH | ecg,ankle | +0.067 | attention |
| MHEALTH | chest,ecg,arm | +0.010 | attention (weak, near 0) |
| MHEALTH | ecg,ankle,arm | +0.005 | attention (weak, near 0) |
| PAMAP2 | chest,ankle | -0.025 | Dempster |
| PAMAP2 | hand,chest,hr | -0.041 | Dempster |
| PAMAP2 | chest,ankle,temp | -0.075 | Dempster |
| PAMAP2 | hand,ankle,hr,temp | -0.048 | Dempster |

Any result, including failure, will be reported.
