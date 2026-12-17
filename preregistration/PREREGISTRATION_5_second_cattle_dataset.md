# Pre-registration 5: synergy test on a second, independent cattle dataset

Written 2026-12-13 08:08 KST, BEFORE any fusion model was trained on this dataset (no runs_uf directory exists yet;
only 2-epoch smoke tests of fold 0 were run to check the code, with tag _smoke, and are excluded).

## Data
Morales-Vargas et al. (2025), Frontiers in Veterinary Science 12:1630083, github.com/WASP-lab/db-cow-walking.
10 Holstein cows on open pasture (Chile), neck collar with two IMUs (BNO055, MPU9250) at 10 Hz, 441 labelled events,
classes walking / grazing / resting / miscellaneous. 5 s windows, 2.5 s stride; events shorter than 5 s dropped
(10,241 windows). Leave-one-cow-out; validation cow = next cow; seed 0; 20 epochs.
Modalities: bacc (BNO055 acceleration, world and body frame, 6 ch), bgyr (BNO055 gyroscope), bori (BNO055 quaternion +
magnetometer), macc (MPU9250 accelerometer), mgyr (MPU9250 gyroscope), mmag (MPU9250 magnetometer).
Unlike MmCows, all sensors sit on one collar and share one rate, so this dataset tests the fusion-rule theory, not the
native-rate encoding.

## Operators: TMC rule (Dempster), Equal-Att (attention), LAvg (linear pool), on the same encoders.

## Indices (gradient boosting, synergy.py)
| Kit | Syn | Ind | Predicted D vs A | Predicted product vs average |
|---|---|---|---|---|
| all six | -0.055 | +0.006 | Dempster | product |
| bacc,bgyr | +0.025 | +0.018 | attention | product |
| macc,mgyr | -0.026 | -0.001 | Dempster | average (weak) |
| bacc,macc | +0.013 | +0.001 | attention (weak) | product (weak) |
| bgyr,mgyr | -0.021 | +0.023 | Dempster | product |
| bacc,mmag | +0.016 | +0.029 | attention | product |
| bacc,bori | -0.020 | +0.010 | Dempster | product |
| macc,mgyr,mmag | -0.067 | +0.015 | Dempster | product |
| bori,mmag | -0.012 | +0.000 | Dempster (weak) | tie |

## Predictions
1. Sign rule for Dempster vs attention on each of the 9 kits as in the table.
2. Spearman(Syn, Dempster - attention) < 0 over the 9 kits.
3. Product beats average where Ind > 0.01 (6 kits: all six, bacc,bgyr, bgyr,mgyr, bacc,mmag, bacc,bori, macc,mgyr,mmag).
4. Unlike the MmCows kits (barn, UWB and leg sensors with strong positive synergy), synergy here is small in magnitude
   (|Syn| <= 0.07) because all sensors are on one collar; we therefore expect small gaps.

Any result, including failure, will be reported.
