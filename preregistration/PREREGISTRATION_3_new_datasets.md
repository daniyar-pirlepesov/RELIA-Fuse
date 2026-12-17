# Prediction 3: synergy index on two new datasets and two more fusion rules (blind analysis)

Written 2026-12-13 01:45 KST.

**Honest status:** this is a blind analysis rather than a pre-registration before training. The fusion models on these
15 kits were launched on 2026-12-11 before this file could be written; a power outage then stopped the session, and
training finished unattended. No fusion result (no summary.json, log or CSV under runs_ds/ or runs_wi/) has been read
before writing this file. The indices below come only from gradient-boosting feature models (synergy.py).

## Datasets (never used before in this project)
- DSADS (UCI 256): five IMUs (torso, right/left arm, right/left leg), 8 subjects, leave-one-subject-out.
- WISDM 2019 (UCI 507): phone and watch accelerometer and gyroscope, 51 subjects in 10 groups, leave-one-group-out.

## Indices (no tuned parameters)
- Syn(S) = F(joint GBM) - F(product of single-modality GBM posteriors)   (as in PREREGISTRATION_2)
- Ind(S) = F(product of posteriors) - F(mean of posteriors)                (new: product vs linear pooling)

## Outcomes (clean macro-F1, seed 0, mean over held-out units)
- Gap_DA = TMC (Dempster) - Equal-Att (attention)
- Gap_DC = TMC - Concat (joint fusion without attention)
- Gap_DL = TMC - LAvg (linear opinion pool of modality posteriors)

## Predictions
1. Sign rule for Gap_DA: Dempster wins iff Syn < 0. DSADS: all 8 kits Syn < 0 -> Dempster on all 8.
   WISDM: all 7 kits Syn > 0 -> attention on all 7.
2. Same sign rule for Gap_DC (concatenation is also a joint operator).
3. Across all 15 kits, Spearman(Syn, Gap_DA) < 0 and Spearman(Syn, Gap_DC) < 0.
4. Ind > 0 on all 15 kits -> the product rule (TMC) beats linear averaging (LAvg) on all 15 kits.
5. Kit-level choice among {TMC, Equal-Att, Concat, LAvg} by the indices (joint operator if Syn > 0, else TMC if
   Ind > 0, else LAvg) has a smaller mean shortfall against the best of the four than any fixed operator.

| Dataset | Kit | Syn | Ind | Predicted D vs A | Predicted D vs LAvg |
|---|---|---|---|---|---|
| DSADS | all five | -0.057 | +0.018 | Dempster | Dempster |
| DSADS | torso,rarm | -0.060 | +0.015 | Dempster | Dempster |
| DSADS | rarm,larm | -0.053 | +0.012 | Dempster | Dempster |
| DSADS | rleg,lleg | -0.018 | +0.007 | Dempster | Dempster |
| DSADS | torso,rleg | -0.057 | +0.012 | Dempster | Dempster |
| DSADS | rarm,rleg | -0.018 | +0.008 | Dempster | Dempster |
| DSADS | torso,larm,lleg | -0.062 | +0.013 | Dempster | Dempster |
| DSADS | rarm,larm,rleg,lleg | -0.055 | +0.001 | Dempster | Dempster (weak) |
| WISDM | all four | +0.028 | +0.011 | attention | Dempster |
| WISDM | pacc,wacc | +0.033 | +0.010 | attention | Dempster |
| WISDM | pacc,pgyr | +0.007 | +0.012 | attention (weak) | Dempster |
| WISDM | wacc,wgyr | +0.007 | +0.021 | attention (weak) | Dempster |
| WISDM | pgyr,wgyr | +0.026 | +0.021 | attention | Dempster |
| WISDM | pacc,wgyr | +0.083 | +0.026 | attention | Dempster |
| WISDM | pacc,pgyr,wacc | +0.052 | +0.016 | attention | Dempster |

Any result, including failure, will be reported.
