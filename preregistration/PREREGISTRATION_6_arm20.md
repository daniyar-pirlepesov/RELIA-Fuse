# Pre-registration 6: synergy test on a third, independent cattle dataset (Arm20)

Written 2026-12-14 09:28 KST, BEFORE any fusion model was trained on this dataset. No fusion run directory, model code or data
windows for Arm20 exist at the time of writing; only the gradient-boosting indices below were computed (v7/s6_syn.py,
v7/arm20/synergy_arm20.csv).

## Data
Arablouei et al. (2023), Multimodal sensor data fusion for in-situ classification of animal behavior using accelerometry and
GNSS data (arXiv 2206.12078); data from github.com/Reza219/Animal_behavior_classification_Acc_GNSS (no licence; research use
only, not redistributed). Angus heifers on pasture (Australia). Five classes: grazing, walking, resting, drinking, other.
Only pre-computed per-window features are public (no raw samples), in two separate tables:
* Arm20c: 8 animals, 11,962 windows of 256 collar-accelerometer samples (50 Hz, ~5.1 s); collar accelerometer features
  (3 means + 3 mean-absolute high-pass values) and collar GNSS features (median speed, median EHPE, distance to water point;
  GNSS at ~1 Hz, ~5 readings per window).
* Arm20e: 6 animals, 10,879 windows of 256 ear-tag accelerometer samples (62.5 Hz, ~4.1 s); ear-tag accelerometer features
  (3 means + 6 high-pass values) and the same three collar GNSS features.
The two tables have different windows, so collar and ear accelerometers cannot be combined: two kits are possible.

**Scope (stated in advance):** Arm20 tests the combination-rule theory only. Because only window features are public, it does
not test native-rate encoding, the corruption scenarios or the resampling baselines.

## Protocol
Leave-one-animal-out; validation animal = next animal; 20 epochs; seeds 0, 1, 2. Each sensor's feature vector is one token
(log1p on the three non-negative GNSS features, then z-score over all windows; no labels used). Operators on the same
per-sensor encoders and evidential heads as in the paper: TMC rule (Dempster), Equal-Att (attention), LAvg (linear pool);
training augmentation = random removal of whole sensors (the M5 part of the paper's augmentation; the other parts have no
meaning for one token per sensor). Also trained, as secondary comparisons on the same footing: RELIA-Fuse-H and Concat;
GBM on all features. Outcome: clean macro-F1 per held-out animal, averaged over seeds, then over animals; gap = TMC rule -
Equal-Att, with cluster-bootstrap 95% CI over animals.

## Indices (gradient boosting, same settings as synergy.py; no tuned parameters)

| Kit | Animals | F joint | F product | F mean | Syn [95% CI over animals] | Ind | Predicted D vs A | Predicted product vs average |
|---|---|---|---|---|---|---|---|---|
| Arm20c: collar acc + GNSS | 8 | 0.781 | 0.763 | 0.746 | +0.018 [+0.004, +0.032] | +0.017 | attention wins | product (TMC) beats LAvg |
| Arm20e: ear acc + GNSS | 6 | 0.645 | 0.613 | 0.600 | +0.032 [+0.006, +0.059] | +0.013 | attention wins | product (TMC) beats LAvg |

Single-sensor GBM F1: collar acc 0.732, GNSS 0.475 (Arm20c); ear acc 0.561, GNSS 0.440 (Arm20e).

## Predictions
1. Sign rule: Equal-Att beats the TMC rule (gap < 0) on both kits.
2. Product-vs-average rule (Ind > 0.01 on both): the TMC rule beats LAvg on both kits.
3. Across all 17 cattle kits (15 earlier + 2 new; UFRO gaps as re-estimated with 3 seeds in v7 step 5), Spearman(Syn, gap) < 0.
4. Leave-one-farm-out (3 farms): the zero-threshold sign rule has a lower mean shortfall than always Dempster, always attention
   and the majority operator of the other farms.

## Known limitations, stated in advance
* Only two kits; prediction 1 is weak evidence on its own (power analysis, v7/power.md).
* On these two kits all candidate indices point the same way (Syn > 0; joint minus best single > 0; the kits mix a 50-62.5 Hz
  accelerometer with ~1 Hz GNSS), so Arm20 cannot tell synergy apart from those alternatives.
* Feature z-scoring uses all windows (label-free); the GBM indices are unaffected by it.

Any result, including failure, will be reported.
