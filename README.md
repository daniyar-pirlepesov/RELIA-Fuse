# RELIA-Fuse

Code for the paper **"RELIA-Fuse: Reliability-Aware Fusion of Multi-Rate Cattle Sensors and a Synergy Index for Choosing the Fusion Rule"** (submitted to *Information Fusion*).

RELIA-Fuse fuses cattle sensor streams at their native sampling rates (10 Hz to one reading per minute), gives each sensor an evidential (Dirichlet) opinion and a learned reliability, and combines the opinions by Dempster's rule or by attention. A synergy index, computed with gradient boosting before any fusion network is trained, chooses between the two rules for a given sensor kit.

The tag `v1.0-submitted` is the exact code state of the originally submitted manuscript. The tag `v1.1-submitted` adds the corrections listed under [Changes since v1.0-submitted](#changes-since-v10-submitted) and the scripts used for the revised results.

## Contents

| Folder | What it holds |
|---|---|
| `src/` | Data preparation, the RELIA-Fuse model and baselines (`model.py`, `baselines.py`), training (`train.py`), corruption scenarios M1 to M5 (`gen_scenarios.py`) and M6 silent faults with fault manifest (`gen_m6.py`), evaluation (`eval_all.py`, `eval_gbm.py`, `eval_scen.py`, `gain90_tests.py`), injected-fault detection (`detect_injected.py`), nested operator selection (`nested_prep.py`, `nested_train.py`, `nested_syn_perfold.py`), label and scenario audits (`label_audit.py`, `m4_check.py`), unit checks of the repairs (`check_fixes.py`), cache fingerprints (`fingerprint.py`), synergy index (`synergy.py`, `syn_ci.py`). `mmcows_table.py` is a historical summary without Gain@90 (use `gain90_tests.py`) |
| `analysis/kits/` | Sensor-kit study: opinion export, synergy ablations, cattle statistics, cost, Arm20 round, cross-farm test, power analysis |
| `analysis/prior/` | Prior-corrected Dempster and TMC rule versus product |
| `analysis/redundancy/` | Disjoint-animal test, small-herd pilot, redundancy-aware evidential rules |
| `analysis/pid/` | Comparison with partial information decomposition and conditional total correlation |
| `analysis/kits53.csv` | Per-kit table (53 sensor kits) behind the rule figure |
| `preregistration/` | The six time-stamped prediction files (rounds 1 to 6) and the SHA-256 hash of round 6, unchanged since they were written |
| `figures/` | Script that draws all paper figures, the saved scores it reads (`figures/data/`), and the Inkscape finishing script |

## Data

No data are included. Download each dataset from its source:

- **MmCows** (dairy cows, barn): https://github.com/neis-lab/mmcows. Data CC BY-NC-SA 4.0. Set `MMCOWS_RAW` to its `sensor_data` folder.
- **UFRO-Collar** (Chile, pasture): https://github.com/WASP-lab/db-cow-walking. No licence stated; not redistributed here.
- **Arm20** (Australia, pasture, window features): https://github.com/Reza219/Animal_behavior_classification_Acc_GNSS. No licence stated; not redistributed here.
- **PAMAP2, MHEALTH, DSADS, WISDM** (human activity): UCI Machine Learning Repository, CC BY 4.0.

The corrupted MmCows test sets (900 files, about 22 GB) are not stored here or in the release: they are regenerated deterministically (seeds 0, 1, 2) from the MmCows data. `src/gen_scenarios.py` writes M1 to M5 to `data/scen/`; `src/gen_m6.py` writes M6 (silent faults) to `data/scen_m6/`, together with the injected-fault manifest `results/m6_fault_manifest.csv` and a check that every clean/M6 pair has identical validity masks and token ages. (`WITH_M6=1` still makes `gen_scenarios.py` add M6 to `data/scen/`, with the same corrected generator.)

Trained model checkpoints for MmCows, PAMAP2, MHEALTH, DSADS and WISDM (2,055 runs) are attached to the `v1.0-submitted` release as `checkpoints_MmCows.zip`, `checkpoints_PAMAP2.zip`, `checkpoints_MHEALTH.zip`, `checkpoints_DSADS.zip` and `checkpoints_WISDM.zip`, each run as `<run>/model.pt` and `<run>/summary.json`; `MANIFEST.csv` lists variant, kit, label fraction, fold, seed and the SHA-256 of every `model.pt`, and `SHA256SUMS.txt` the checksum of each zip. Run names follow `<variant>[_K<kit>]_lf<label fraction>_f<fold>_s<seed>`; `pretrain/model.pt` is the self-supervised pre-training checkpoint. The `v1.1-submitted` release adds `checkpoints_mmcows_repaired_baselines.zip` (GRU-D, BRITS and Grid-TF retrained with the repaired code) and `checkpoints_mmcows_nested_selection.zip` (inner-fold runs of the nested selection, named `u<outer>_t<inner test>_<operator>`), with checksums in `SHA256SUMS_v1.1.txt`. The GRU-D, BRITS and Grid-TF checkpoints of `v1.0-submitted` were trained with the earlier `baselines.py`; evaluate them with the `@legacy` option of `eval_all.py`. Checkpoints trained on UFRO-Collar and Arm20 are not redistributed because those datasets carry no licence; they are available from the corresponding author on request. Corrupted MmCows test sets and models trained on MmCows are MmCows derivatives and fall under its CC BY-NC-SA 4.0 licence.

## Setup

Python 3.10 or later, and a CUDA GPU for training and for the neural evaluators (`eval_all.py`, `eval_scen.py`, `detect_injected.py` use `cuda` and do not fall back to the CPU; experiments ran on one NVIDIA RTX 2060, 6 GB, Windows).

```
pip install -r requirements.txt
```

Scripts in `analysis/` read and write results under the folder given by the environment variable `RELIA_ROOT` (expected layout: `IF_fusion/` with `src/`, `data/`, `runs*/`, `results*/`, plus `kits/`, `prior/`, `redundancy/` and `pid/`). Paths use Windows separators.

## Reproducing the MmCows results

All commands run from `src/` in a clean workspace. Keep the two checkpoint archives in separate folders: the original and the repaired baselines use the same run names (for example `grud_lf1.0_f0_s0`).

| Folder | Release asset | Contents |
|---|---|---|
| `runs/` | `checkpoints_MmCows.zip` (`v1.0-submitted`) | every neural MmCows run of the paper except the repaired baselines; also `pretrain/`. Gradient-boosting models are not included: `run_gbm.py` refits them |
| `runs_repaired/` | `checkpoints_mmcows_repaired_baselines.zip` (`v1.1-submitted`) | GRU-D, BRITS, BRITS-aux and Grid-TF retrained with the repaired `baselines.py` |
| `runs_nested/` | `checkpoints_mmcows_nested_selection.zip` (`v1.1-submitted`) | inner-fold runs of the nested selection |

Check each zip against `SHA256SUMS.txt` / `SHA256SUMS_v1.1.txt` before unpacking.

**1. Data and test sets**

```
python preprocess.py           # MmCows sensor files -> data/cache
python preprocess_ref.py       # reference barometer (fixed tags T13/T14) -> data/cache/ref_<day>/ref_pressure.npy
python check_baro.py           # fails if any cow-day has no reference or an empty pressure differential
python build_windows.py        # windows at native rates -> data/windows/labelled_s10.npz
python gen_scenarios.py        # corruption scenarios M1-M5 -> data/scen
python gen_m6.py               # silent faults M6 -> data/scen_m6, results/m6_fault_manifest.csv, results/m6_mask_check.csv
```

**Do not skip `preprocess_ref.py`.** The pressure stream is the cow's pressure minus the reference barometer. Without `data/cache/ref_<day>/ref_pressure.npy` the pressure differential is set to missing for every window, without an error, so every model is trained and tested without pressure. `check_baro.py` stops with an error if this happens.

Smoke test with one fold (after unpacking `checkpoints_MmCows.zip` into `runs/`). It scores RELIA-Fuse-H on the clean data of cow C01 and writes `results/smoke_metrics.csv` with one row per seed. The expected `macro_f1` values are 0.8018 (seed 0) and 0.8180 (seed 1). A much lower value usually means the pressure stream is missing (see above).

```
python eval_all.py smoke "relia3=relia3_lf1.0@../runs" --folds 0-0 --scen clean
```

**2. Table 1 and the three Holm families.** Method names on the left of `=` are the labels written to the metrics files. The `v1.2-submitted` per-cow tables, which are kept unchanged, use older labels for the four repaired baselines; join on the checkpoint prefix:

| This command | `v1.2-submitted` label | Checkpoint prefix |
|---|---|---|
| `grid_tf_repaired` | `grid_tf_v25` | `grid_tf_lf1.0` |
| `grud_repaired` | `grud_v25` | `grud_lf1.0` |
| `brits_repaired` | `brits_v25` | `brits_lf1.0` |
| `brits_a003_repaired` | `brits_a003_v25` | `brits_a003_lf1.0` |

```
# evalA: 8 methods, 130 checkpoints -> results/evalA_metrics.csv (11,830 rows: clean + 6 scenarios x 5 severities x 3 seeds per checkpoint)
python eval_all.py evalA "relia3=relia3_lf1.0@../runs" "relia2=relia2_lf1.0@../runs" "equal=equal_lf1.0@../runs" "concat=concat_lf1.0@../runs" "tokfuse=tokfuse_lf1.0@../runs" "moe=moe_lf1.0@../runs" "late=late_lf1.0@../runs" "tmc=tmc_lf1.0@../runs"
# evalC: repaired baselines, 4 methods, 60 checkpoints -> results/evalC_metrics.csv (5,460 rows)
python eval_all.py evalC "grid_tf_repaired=grid_tf_lf1.0@../runs_repaired" "grud_repaired=grud_lf1.0@../runs_repaired" "brits_repaired=brits_lf1.0@../runs_repaired" "brits_a003_repaired=brits_a003_lf1.0@../runs_repaired"
# GBM -> results/evalGBM_metrics.csv (910 rows)
python run_gbm.py
python eval_gbm.py
# five supplementary comparators of the robustness and M6 families (Table S2): M6 from eval_all, M1-M5 from eval_scen
python eval_all.py evalB "relia=relia_lf1.0@../runs" "relia_pt=relia_pt_lf1.0@../runs" "norelsup=norelsup_lf1.0@../runs" "softmax=softmax_lf1.0@../runs" "noaug=noaug_lf1.0@../runs" --scen clean,M6
python eval_scen.py relia_lf1.0 relia_pt_lf1.0 norelsup_lf1.0 softmax_lf1.0 noaug_lf1.0   # M1-M5 rows of results/scen_<prefix>.csv
# Gain@90 endpoint (M1-M5, full class set): RELIA-Fuse-H against the 12 other methods of evalA, evalC and GBM, Holm over 12
python gain90_tests.py relia3 ../results/evalA_metrics.csv ../results/evalC_metrics.csv ../results/evalGBM_metrics.csv   # also writes results/grud_learned_decay.csv from the repaired GRU-D runs in runs_repaired/
```

The robustness (M1-M5) and M6 families compare RELIA-Fuse-H with 17 methods each: the 12 of the Gain@90 family plus the five supplementary comparators. The Gain@90 family has 12 comparisons (evalA, evalC and GBM only). The per-cow values and the roster of all three families are in `holm_families_per_cow.csv` and `holm_families_roster.csv` of the `v1.2-submitted` release.

`eval_all.py` refuses to write into an existing output tag. Use a new tag whenever the method list, the data or the scenario list changes. Run records written before `v1.5` key model hashes by run folder only; start a new tag after updating. Before evaluating, it stops if any requested method has no checkpoint in a requested fold or different model seeds in different folds. `--resume` continues an interrupted run only if the stored run record (`results/<tag>_metrics.run.json`: methods, folds, scenarios, severities, seeds, data and source hashes, the SHA-256 of every `model.pt`, and the size and time stamp of every scenario file read from a folder without a fingerprint) matches, and it skips a fold only if its rows are exactly the expected (method, fold, model seed, scenario, severity, scenario seed) keys. `gen_m6.py` and `nested_prep.py` reuse cached outputs only if the fingerprint stored next to them (SHA-256 of the code and of the inputs) matches; otherwise they stop, and `FORCE_REBUILD=1` rebuilds. Input files are keyed by their path relative to the common data folder (from `v1.4` on; the `v1.3` fingerprint keyed them by file name only, so two cow-days with the same file name shared one entry). Fingerprints written by `v1.3` therefore no longer match: rebuild those outputs in a new folder.

**3. Fault detection (Table 2)**

```
python detect_injected.py relia2_lf1.0 equal_lf1.0   # -> results/inj_det_*, inj_mag_*, inj_dropfix_*, inj_falsealarm_*.csv
```

`detect_injected.py` writes `inj_`-prefixed files. For the published Table 2, use `release_extras_v13.zip` of `v1.3-submitted` (its member names use Windows separators; extract with a tool that converts them, e.g. 7-Zip, or Python's `zipfile` with `name.replace('\\', '/')`). From the extracted folder:

```
python episodes.py            # checks the episode counts against episodes_per_cow.csv
python rebuild_table2.py      # recording comparisons, restore- and healthy-target controls, detection, flags, episodes
python localise_summary.py    # within-window identification (last row of Table 2)
```

For the identification row, read `rank_faulty` in `localisation_by_stream.csv` for method `RELIA-Fuse-A`, score `conflict`, reference `manifest` and stratum `all`. These scripts start from the deposited per-group records; `restore_control.py` and `localise.py` in the same zip produce them from the checkpoints and the M6 test sets (GPU). The `v1.2-submitted` extras hold only the first rows of Table 2.

**4. Nested operator selection**

```
python nested_prep.py norm                    # outer-cow-free normalisation and inner folds -> data/nested, results/nested_folds.csv
python nested_syn_perfold.py syn              # nested synergy index per outer cow (per-fold inputs, 7 fixed classes) -> results/nested_syn_perfold.csv
python nested_syn_perfold.py perturb 0,5,9 --out nested_syn_invariance   # perturbation-invariance check
python nested_train.py equal,concat,tmc 20    # inner-fold training runs -> runs_nested/ (GPU; or unpack checkpoints_mmcows_nested_selection.zip)
```

`nested_syn_perfold.py` is the generator of the per-fold synergy values reported in the paper. `nested_prep.py syn` is the earlier global-input version (`results/nested_syn.csv`), kept for comparison.

**5. Other checks**

```
python synergy.py "imu,uwb"    # synergy index of a sensor kit (one or more kits, streams comma-separated)
python label_audit.py          # label purity per window; strict set -> data/strict_keep.npy (train.py --keep)
python m4_check.py             # M4 thinning uses no random numbers: the three seeds give identical files
python check_fixes.py          # unit checks of the repairs listed below
```

Training a model from scratch: `python train.py --variant relia --fold 0 --seed 0` (run names follow `<variant>[_K<kit>]_lf<label fraction>_f<fold>_s<seed>`).

## Drawing the figures

`figures/data/` holds the saved scores behind the four supplementary figures, so they can be drawn without a GPU, the datasets or the checkpoints. From the repository root:

```
python figures/make_figures.py figures/data analysis/kits53.csv figures_out
```

| Paper figure | Output file | Input |
|---|---|---|
| Fig. S1, MmCows robustness | `fig2_robustness.pdf` | `figures/data/results/scen_*.csv` |
| Fig. S2, PAMAP2 robustness | `fig2_robustness_p2.pdf` | `figures/data/results_p2/scen_*.csv` |
| Fig. S3, label efficiency | `fig4_label_efficiency.pdf` | `figures/data/runs/*/summary.json` (the same runs are in `checkpoints_MmCows.zip`; only the local path of the pre-training checkpoint was shortened) |
| Fig. S4, learned reliability | `fig3_reliability.pdf` | `figures/data/results/rel_relia2_lf1.0.npz` |
| Synergy-rule figure | `fig2_synergy_rule.pdf` | `analysis/kits53.csv` |

The script also draws the overview figure and the graphical abstract; `figures/inkscape_finish.py` applies their final text spacing. It uses Arial if installed, otherwise Liberation Sans (the paper's figures use Liberation Sans).

Each `scen_*.csv` row is one test set: method, held-out unit (`fold`), model seed, scenario, severity, scenario seed, macro-F1, balanced accuracy, ECE and negative log-likelihood. Method names: `relia3` RELIA-Fuse-H, `equal` Equal-Att, `concat` Concat, `tmc` TMC rule, `grid_tf` Grid Transformer, `grud` GRU-D, `gbm` features with gradient boosting, `noaug` first attention model without corruption training.

- **MmCows** scores use the corrected M6 test sets and the repaired, retrained Grid Transformer and GRU-D. Averaged over cows and seeds they give the values of Table 1.
- **PAMAP2** scores use the original baselines and the corrected M6 test sets.

## Changes since v1.0-submitted

- **Silent stuck fault (M6) keeps validity masks.** The stuck branch of `Missingness._silent` (`data.py`) copied a whole donor row, NaNs included, so it could fill natural gaps or erase all observations. It now takes the nearest fully observed row and writes the stuck value only into observed entries. Masks and token ages are unchanged, and the random stream (which streams are faulted, fault types, noise, drift) is the same as before.
- **The same correction for PAMAP2.** `p2_prep.py` had the same stuck fault, which mainly removed heart-rate readings; all 120 M6 test sets were affected. It now writes the stuck value only into observed entries. The saved models were re-evaluated without retraining. `mh_prep.py` and `ext_prep.py` keep the original line: MHEALTH and UFRO-Collar windows have no missing readings, so it does not change their masks.
- **Injected-fault ground truth.** Every fault decision is logged (`results/m6_fault_manifest.csv`, from `gen_m6.py`); `detect_injected.py` scores the detectors against it with a paired clean/M6 design and reports false alarms per monitored hour.
- **GRU-D and BRITS input decay.** `gx` and `bx` started at 0, at the kink of the ReLU, so the input-decay path received no gradient; `gx` now starts in the active region. The learned values are saved in `summary.json`.
- **BRITS reverse pass.** The backward direction now receives the time to the next observation (`backward_gaps`) instead of the flipped time since the last one.
- **Grid-TF observed flag.** An explicit ever-observed flag replaces `D < 599`, which was also true for streams never observed in the window.
- **Gain@90 class set.** `risk_coverage` keeps the class set of the full held-out labels at every coverage level, so a class whose windows are all rejected counts as F1 = 0; `coverage_by_class` reports coverage per class. The earlier rule remains available as `fixed_labels=False`.
- **Nested selection.** `nested_prep.py` and `nested_train.py` choose the fusion operator without the outer test cow (normalisation statistics, synergy index and inner training all exclude it); `train.py` gains `--windows`, `--keep`, `--train_cows`, `--val_cow`, `--test_cow` and `--out`.
- **Exporter file name.** `analysis/kits/s9_export.py` wrote its compact table over `kits53_export.csv`; the compact table now goes to `kits53_compact.csv`, and `kits53_export.csv` keeps the full table read by `analysis/pid` and `analysis/redundancy`.

## Changes for the third review round

- **No silent reuse of outputs.** `eval_all.py` refuses an existing output tag unless `--resume` is given, and on resume checks the run record and the exact key set of each fold before skipping it. `gen_m6.py` and `nested_prep.py` store a fingerprint (SHA-256 of code and inputs) next to their outputs and stop on a mismatch (`fingerprint.py`).
- **Per-fold nested synergy generator.** `nested_syn_perfold.py` computes the nested synergy index from per-fold normalised inputs with a fixed seven-class vocabulary, using only the nine non-outer cows, and includes the perturbation-invariance check.
- **Complete command chain.** The README names each checkpoint archive and folder, gives the full method lists of `evalA`, `evalB`, `evalC` and GBM, and the Gain@90 command.

## Changes in v1.7-submitted

- **PAMAP2 test sets are never reused silently.** `p2_prep.py scen` skipped existing files, so M6 files made before `v1.6` survived a rerun. It now stores a fingerprint (SHA-256 of code, raw recordings and normalisation statistics) and stops if existing files have none or do not match; `FORCE_REBUILD=1` regenerates them.
- **No MmCows files needed for the other datasets.** The project root moved to `paths.py`, so the scripts for PAMAP2, MHEALTH, DSADS, WISDM, UFRO-Collar and Arm20 no longer open the MmCows cache on import.
- **Gain@90 removed from `mmcows_table.py`.** It used clean data and the earlier class rule.
- **Ties in Gain@90.** Windows with equal confidence at the 90% cutoff are kept in the order returned by `numpy.argsort`, which can depend on the software and hardware, so the third decimal can change (MHEALTH Grid-TF: 0.0163 published, 0.0164 to 0.0170 with other orders).

## Citation

Repository: https://github.com/daniyar-pirlepesov/RELIA-Fuse

If you use this code, please cite the paper (reference to be added on acceptance).

## Licence

Code: MIT (see `LICENSE`). Data and data derivatives keep the licences of their sources (above).
