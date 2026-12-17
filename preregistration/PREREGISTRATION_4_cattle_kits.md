# Pre-registration 4: synergy and product-vs-average indices on new dairy-cattle sensor kits

Written 2026-12-13 02:55 KST, BEFORE any fusion model was trained on these kits.
No run directory for these kits exists under runs/ at the time of writing.

## Data and protocol
MmCows, 10 cows, leave-one-cow-out (validation cow = next cow), seed 0, 12 epochs (reduced from 20 for compute;
the same for every operator within a kit). Operators on the same native-rate encoders: TMC rule (Dempster),
Equal-Att (attention), LAvg (linear opinion pool). Outcome: clean macro-F1, mean over the 10 held-out cows.

## Indices (computed with gradient boosting, synergy.py; no tuned parameters)
- Syn = F(joint GBM) - F(product of single-modality posteriors)
- Ind = F(product of posteriors) - F(mean of posteriors)

| Kit | Syn | Ind | Predicted: Dempster vs attention | Predicted: product (TMC) vs average (LAvg) |
|---|---|---|---|---|
| neck IMU + ankle | +0.104 | -0.074 | attention wins | average wins |
| UWB + ankle | +0.131 | -0.111 | attention wins | average wins |
| neck IMU + UWB | -0.008 | +0.019 | Dempster wins (weak: Syn near 0) | product wins |

Also computed but not trained (compute): neck IMU + head + UWB (Syn +0.009, Ind +0.037),
neck IMU + UWB + ankle + core temp. (+0.129, -0.102), head + pressure + ankle (+0.099, -0.060).

## Predictions
1. Sign rule: attention beats Dempster on the two ankle kits; Dempster beats attention on neck IMU + UWB.
2. Product-vs-average rule: LAvg beats TMC on the two ankle kits; TMC beats LAvg on neck IMU + UWB.
   (This is the first test in which the index predicts that averaging should win; on the 15 human kits of round 3,
   Ind was positive everywhere and the product won 14 of 15.)
3. Across the 3 new kits plus the 3 earlier MmCows kits, Spearman(Syn, Dempster - attention) < 0.

Any result, including failure, will be reported.
