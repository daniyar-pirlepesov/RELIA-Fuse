# Changelog

The version used in the paper is `v1.7-submitted`. Earlier releases and their files are unchanged. Dates are the original release dates (UTC). The releases were uploaded again on 31 December 2026 with unchanged files.

## On `main` after v1.7-submitted

Labels, comments and documentation only; no computation or result changes.

- **Labels.** `s2_ablation.py`, `s2_report.py` and `s9_export.py` call the pooled later rounds "predicted" instead of "prereg", because 15 of these kits (round 3) were predicted blind, after training. The axis label of the synergy-rule figure and the burst-length comment in `mh_prep.py` are corrected.
- **Documentation.** The list of changes moved from the README to this file, and `CITATION.cff` was added.

## v1.7-submitted (2026-12-30)

- **PAMAP2 test sets are never reused silently.** `p2_prep.py scen` skipped existing files, so M6 files made before `v1.6` survived a rerun. It now stores a fingerprint (SHA-256 of code, raw recordings and normalisation statistics) and stops if existing files have none or do not match; `FORCE_REBUILD=1` regenerates them.
- **No MmCows files needed for the other datasets.** The project root moved to `paths.py`, so the scripts for PAMAP2, MHEALTH, DSADS, WISDM, UFRO-Collar and Arm20 no longer open the MmCows cache on import.
- **Gain@90 removed from `mmcows_table.py`.** It used clean data and the earlier class rule.
- **Ties in Gain@90.** Windows with equal confidence at the 90% cutoff are kept in the order returned by `numpy.argsort`, which can depend on the software and hardware, so the third decimal can change (MHEALTH Grid-TF: 0.0163 published, 0.0164 to 0.0170 with other orders).

## v1.6-submitted (2026-12-30)

- **Figure data.** `figures/data/` holds the saved scores behind the four supplementary figures, so they can be redrawn without a GPU, the datasets or the checkpoints.
- **Silent stuck fault in PAMAP2 (M6).** `p2_prep.py` had the stuck fault that `v1.1-submitted` corrected for MmCows, which mainly removed heart-rate readings; all 120 M6 test sets were affected. It now writes the stuck value only into observed entries. The saved models were re-evaluated without retraining. `mh_prep.py` and `ext_prep.py` keep the original line: MHEALTH and UFRO-Collar windows have no missing readings, so it does not change their masks.

## v1.5-submitted (2026-12-21)

- **GRU-D decay report.** `gain90_tests.py` reads the learned GRU-D input decay from the repaired runs (`runs_repaired/grud_*`) and stops with a clear message if none are found.
- **Run records.** `eval_all.py` keys model hashes by method and run folder, and stops if a fold lists the same seed twice.

## v1.4-submitted (2026-12-21)

- **Cache keys for files with the same name.** `fingerprint.py` keys input files by their path relative to the common data folder instead of by file name only.
- **Requested roster check.** `eval_all.py` stops if a requested method has no checkpoint in a requested fold or different model seeds in different folds. The run record also holds the folds, the SHA-256 of every `model.pt`, and the size and time stamp of every scenario file read from a folder without a fingerprint.

## v1.3-submitted (2026-12-20)

- **No silent reuse of outputs.** `eval_all.py` refuses an existing output tag unless `--resume` is given, and on resume checks the run record and the exact key set of each fold before skipping it. `gen_m6.py` and `nested_prep.py` store a fingerprint (SHA-256 of code and inputs) next to their outputs and stop on a mismatch (`fingerprint.py`).
- **Per-fold nested synergy generator.** `nested_syn_perfold.py` computes the nested synergy index from per-fold normalised inputs with a fixed seven-class vocabulary, using only the nine non-outer cows, and includes the perturbation-invariance check.
- **Complete command chain.** The README names each checkpoint archive and folder, gives the full method lists of `evalA`, `evalB`, `evalC` and GBM, and the Gain@90 command.
- **Attached files.** `release_extras_v13.zip` holds the records and scripts that rebuild the fault-detection table.

## v1.2-submitted (2026-12-19)

- **Pressure check.** `check_baro.py` stops with an error if the reference-pressure step (`preprocess_ref.py`) was skipped; the README describes that step and a one-fold smoke test.
- **Attached files.** `release_extras.zip` holds the injected-fault manifest, the mask, age and normalisation checks, the per-fold nested synergy values, and the per-cow values and roster of the three Holm families.

## v1.1-submitted (2026-12-18)

- **Silent stuck fault (M6) keeps validity masks.** The stuck branch of `Missingness._silent` (`data.py`) copied a whole donor row, NaNs included, so it could fill natural gaps or erase all observations. It now takes the nearest fully observed row and writes the stuck value only into observed entries. Masks and token ages are unchanged, and the random stream (which streams are faulted, fault types, noise, drift) is the same as before.
- **Injected-fault ground truth.** Every fault decision is logged (`results/m6_fault_manifest.csv`, from `gen_m6.py`); `detect_injected.py` scores the detectors against it with a paired clean/M6 design and reports false alarms per monitored hour.
- **GRU-D and BRITS input decay.** `gx` and `bx` started at 0, at the kink of the ReLU, so the input-decay path received no gradient; `gx` now starts in the active region. The learned values are saved in `summary.json`.
- **BRITS reverse pass.** The backward direction now receives the time to the next observation (`backward_gaps`) instead of the flipped time since the last one.
- **Grid-TF observed flag.** An explicit ever-observed flag replaces `D < 599`, which was also true for streams never observed in the window.
- **Gain@90 class set.** `risk_coverage` keeps the class set of the full held-out labels at every coverage level, so a class whose windows are all rejected counts as F1 = 0; `coverage_by_class` reports coverage per class. The earlier rule remains available as `fixed_labels=False`.
- **Nested selection.** `nested_prep.py` and `nested_train.py` choose the fusion operator without the outer test cow (normalisation statistics, synergy index and inner training all exclude it); `train.py` gains `--windows`, `--keep`, `--train_cows`, `--val_cow`, `--test_cow` and `--out`.
- **Exporter file name.** `analysis/kits/s9_export.py` wrote its compact table over `kits53_export.csv`; the compact table now goes to `kits53_compact.csv`, and `kits53_export.csv` keeps the full table read by `analysis/pid` and `analysis/redundancy`.
- **Attached files.** Checkpoints of the repaired baselines (60 runs) and of the nested selection (90 runs).

## v1.0-submitted (2026-12-17)

- First public version, with 2,055 trained checkpoints for MmCows, PAMAP2, MHEALTH, DSADS and WISDM.
