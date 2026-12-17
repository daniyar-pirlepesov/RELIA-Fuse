# RELIA-Fuse

Code for the paper **"RELIA-Fuse: Reliability-Aware Fusion of Multi-Rate Cattle Sensors and a Synergy Index for Choosing the Fusion Rule"** (submitted to *Information Fusion*).

RELIA-Fuse fuses cattle sensor streams at their native sampling rates (10 Hz to one reading per minute), gives each sensor an evidential (Dirichlet) opinion and a learned reliability, and combines the opinions by Dempster's rule or by attention. A synergy index, computed with gradient boosting before any fusion network is trained, chooses between the two rules for a given sensor kit.

The tag `v1.0-submitted` is the exact code state of the submitted manuscript. Later commits may add fixes or features.

## Contents

| Folder | What it holds |
|---|---|
| `src/` | Data preparation, the RELIA-Fuse model and baselines (`model.py`, `baselines.py`), training (`train.py`), corruption scenarios M1 to M6 (`gen_scenarios.py`, `eval_scen.py`), synergy index (`synergy.py`, `syn_ci.py`) |
| `analysis/kits/` | Sensor-kit study: opinion export, synergy ablations, cattle statistics, cost, Arm20 round, cross-farm test, power analysis |
| `analysis/prior/` | Prior-corrected Dempster and TMC rule versus product |
| `analysis/redundancy/` | Disjoint-animal test, small-herd pilot, redundancy-aware evidential rules |
| `analysis/pid/` | Comparison with partial information decomposition and conditional total correlation |
| `analysis/kits53.csv` | Per-kit table (53 sensor kits) behind the rule figure |
| `preregistration/` | The six time-stamped prediction files (rounds 1 to 6) and the SHA-256 hash of round 6, unchanged since they were written |
| `figures/` | Script that draws all paper figures from the results, and the Inkscape finishing script |

## Data

No data are included. Download each dataset from its source:

- **MmCows** (dairy cows, barn): https://github.com/neis-lab/mmcows. Data CC BY-NC-SA 4.0. Set `MMCOWS_RAW` to its `sensor_data` folder.
- **UFRO-Collar** (Chile, pasture): https://github.com/WASP-lab/db-cow-walking. No licence stated; not redistributed here.
- **Arm20** (Australia, pasture, window features): https://github.com/Reza219/Animal_behavior_classification_Acc_GNSS. No licence stated; not redistributed here.
- **PAMAP2, MHEALTH, DSADS, WISDM** (human activity): UCI Machine Learning Repository, CC BY 4.0.

The corrupted MmCows test sets are not stored here: `src/gen_scenarios.py` regenerates them deterministically (seeds 0, 1, 2) from the MmCows data. Trained model checkpoints for MmCows, PAMAP2, MHEALTH, DSADS and WISDM (2,055 runs) are attached to the `v1.0-submitted` release as `checkpoints_<dataset>.zip`, each run as `<run>/model.pt` and `<run>/summary.json`; `MANIFEST.csv` lists variant, kit, label fraction, fold, seed and the SHA-256 of every `model.pt`, and `SHA256SUMS.txt` the checksum of each zip. Run names follow `<variant>[_K<kit>]_lf<label fraction>_f<fold>_s<seed>`; `pretrain/model.pt` is the self-supervised pre-training checkpoint. Checkpoints trained on UFRO-Collar and Arm20 are not redistributed because those datasets carry no licence; they are available from the corresponding author on request. Corrupted MmCows test sets and models trained on MmCows are MmCows derivatives and fall under its CC BY-NC-SA 4.0 licence.

## Setup

Python 3.10 or later, and a CUDA GPU for training (experiments ran on one NVIDIA RTX 2060, 6 GB, Windows).

```
pip install -r requirements.txt
```

Scripts in `analysis/` read and write results under the folder given by the environment variable `RELIA_ROOT` (expected layout: `IF_fusion/` with `src/`, `data/`, `runs*/`, `results*/`, plus `kits/`, `prior/`, `redundancy/` and `pid/`). Paths use Windows separators.

## Typical run (MmCows)

```
cd src
python preprocess.py           # MmCows sensor files -> data/cache
python build_windows.py        # windows at native rates
python train.py --variant relia --fold 0 --seed 0
python gen_scenarios.py        # corruption scenarios M1-M6
python eval_scen.py relia_lf1.0 # robustness evaluation of the trained runs
python synergy.py              # synergy index per sensor kit
```

## Citation

Repository: https://github.com/daniyar-pirlepesov/RELIA-Fuse

If you use this code, please cite the paper (reference to be added on acceptance).

## Licence

Code: MIT (see `LICENSE`). Data and data derivatives keep the licences of their sources (above).
