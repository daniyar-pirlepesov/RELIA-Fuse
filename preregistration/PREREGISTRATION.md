# Pre-registered prediction: when does Dempster combination beat attention fusion?

Written 2026-12-11 ~02:20 KST, before any fusion-model result on MHEALTH or on any sensor subset was inspected.
Development data used to choose the index and threshold: the two full kits already reported (MmCows, PAMAP2).

## Index (computed from cheap feature models, no fusion model)
For a sensor kit S, leave-one-group-out HistGBM macro-F1 with all of S (F_all) and with each single modality (F_m).

- Primary: rho(S) = mean_m F_m / F_all  (how informative a typical modality is on its own; low = many weak sources)
- Secondary: C(S) = F_all - max_m F_m  (gain from combining over the best single modality)

## Outcome
Delta(S) = clean macro-F1 of TMC (Dempster combination of modality opinions) minus clean macro-F1 of Equal-Att
(attention fusion), same native-rate encoders, same protocol, seed 0, mean over held-out groups.

## Development points
- MmCows full kit: rho = 0.444, Delta = 0.735 - 0.768 = -0.033 (attention wins)
- PAMAP2 full kit: rho = 0.673, Delta = 0.886 - 0.767 = +0.119 (Dempster wins)

## Predictions (test points: MHEALTH full kit and all subsets)
1. Primary: Spearman correlation between rho and Delta across all test kits is positive.
2. Threshold rule: Dempster wins (Delta > 0) when rho > 0.56 (midpoint of the development values); attention wins when rho < 0.56.
3. Secondary: C is less predictive than rho (|Spearman| smaller); no sign is predicted for C, because C did not separate the development points (0.042 vs 0.025).

Test kits and rho known at writing time:
- MHEALTH chest,ecg,ankle,arm 0.700 -> Dempster
- MHEALTH chest,ankle,arm 0.877 -> Dempster
- MHEALTH chest,ecg 0.590 -> Dempster (close to threshold)
- MHEALTH ankle,arm 0.888 -> Dempster
- MHEALTH chest,arm 0.921 -> Dempster
- MHEALTH ecg,arm 0.630 -> Dempster
- MmCows imu,head,baro 0.729 -> Dempster
- MmCows imu,uwb,ankle 0.687 -> Dempster
- PAMAP2 subsets (hand,chest,ankle; hand,ankle; chest,hr,temp; hand,hr,temp; ankle,hr; hand,chest): rho computed by the same script; prediction follows the threshold rule.

Addendum ~02:40 KST (index values only; no fusion result inspected): PAMAP2 subsets rho = hand,chest,ankle 0.890;
hand,ankle 0.903; chest,hr,temp 0.624; hand,hr,temp 0.622; ankle,hr 0.710; hand,chest 0.933 -> all predicted Dempster.
Limitation noted in advance: most test kits lie above the threshold, so the rank correlation (prediction 1) is the
more informative test; the two MmCows subsets are the sharpest test because the full MmCows kit favours attention.

Any result, including a failed prediction, will be reported.
