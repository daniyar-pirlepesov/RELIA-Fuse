import os as _os; RELIA_ROOT = _os.environ.get("RELIA_ROOT", ".")  # folder holding IF_fusion/, kits/, prior/, redundancy/, pid/
import json, pandas as pd
cpu = [json.loads(l) for l in open(RELIA_ROOT + r"\kits\cost_cpu.jsonl", encoding="utf-8-sig") if l.strip()]
syn = [json.loads(l) for l in open(RELIA_ROOT + r"\kits\cost_syn.jsonl", encoding="utf-8-sig") if l.strip()]
gpu = pd.read_csv(RELIA_ROOT + r"\kits\cost_gpu_train.csv")
NM = {"tmc": "TMC rule (Dempster)", "equal": "Equal-Att (attention)", "relia3": "RELIA-Fuse-H", "grid_tf": "Grid-TF", "lavg": "LAvg", "grud": "GRU-D"}
L = ["# Cost (step 4)\n", "Machine: Intel i7-10700 (8 cores / 16 threads), 7.9 GB RAM, NVIDIA RTX 2060 6 GB. While these timings ran, the GPU was "
     "training step 5 in the background, which used part of one CPU core; CPU numbers are therefore slightly pessimistic.\n",
     "## (a) Computing Syn for one kit (CPU only, from scratch)\n",
     "Features + leave-one-cow-out HistGradientBoosting for every single modality and for the joint model (M+1 models x folds), "
     "exactly as synergy.py; the reproduced Syn equals the paper's value.\n", "| Dataset | Kit | Windows | Folds | Models trained | Syn | Wall time |", "|---|---|---|---|---|---|---|"]
for s in syn:
    M = len(s["kit"].split(","))
    L.append(f"| {s['ds']} | {s['kit']} | {s['n_windows']:,} | {s['groups']} | {(M + 1) * s['groups']} | {s['syn']:+.3f} | {s['seconds_syn'] / 60:.1f} min |")
L += ["", "## (b) GPU time to train one operator on one kit (all folds)\n",
      "From the training logs (sum over folds of the training-loop time; about 10-20 s start-up per fold not included). "
      "Validation-based operator selection needs one such run per candidate operator, e.g. 3 operators (TMC rule, Equal-Att, LAvg) = 3x.\n",
      "| Dataset | Kit | Operator | Folds | Epochs | GPU min, all folds | s per fold |", "|---|---|---|---|---|---|---|"]
for r in gpu.itertuples():
    L.append(f"| {r.dataset} | {r.kit} | {NM.get(r.operator, r.operator)} | {r.folds} | {r.epochs} | {r.gpu_minutes_all_folds:.1f} | {r.sec_per_fold:.0f} |")
L += ["", "The MmCows full-kit training logs were overwritten by later runs with the same file name (logs/ is shared by all datasets), so the "
      "full-kit MmCows time is not available from logs; the 3-modality MmCows kits (20 epochs) took 40-61 GPU minutes per operator.", "",
      "## (c) Inference cost on MmCows (full kit, 8 streams), CPU, batch of 1 window\n",
      "| Model | Parameters used | Total in class | FLOPs per window | Latency 1 thread, median (p95) | Latency 4 threads, median (p95) | fp32 weights | Peak RAM: process / python+torch baseline |",
      "|---|---|---|---|---|---|---|---|"]
for c in cpu:
    L.append(f"| {NM[c['model']]} | {c['params_used']:,} | {c['params_total']:,} | {c['flops_per_window'] / 1e6:.1f} M | {c['ms_b1_1thr_median']:.1f} ms "
             f"({c['ms_b1_1thr_p95']:.1f}) | {c['ms_b1_4thr_median']:.1f} ms ({c['ms_b1_4thr_p95']:.1f}) | {c['model_fp32_MB']:.1f} MB | "
             f"{c['peak_working_set_MB']:.0f} / {c['peak_base_MB']:.0f} MB |")
L += ["", "Parameters used = parameters that receive a gradient in this operator's forward pass (the shared model class also holds unused "
      "heads). FLOPs from torch.utils.flop_counter (matrix multiplications and convolutions; element-wise ops not counted). Peak RAM includes "
      "one backward pass used to count parameters, so the model's inference footprint is at most the difference to the baseline "
      "(about 110-155 MB). Four threads do not help at batch size 1: the encoders run one small modality at a time.", ""]
open(RELIA_ROOT + r"\kits\cost.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
