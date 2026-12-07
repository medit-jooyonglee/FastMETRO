#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# This script lives in the FastMETRO submodule (smiledesign/modules/fastmetro/scripts), but every
# command below runs from the iSmileNet repo root, where realtime_ios_registration/ is.
# Logs, PID files and stage markers stay in the repo root as before. Override with AURAFIT_REPO_DIR.
repo_dir="${AURAFIT_REPO_DIR:-$(cd "$script_dir/../../../.." && pwd)}"
if [[ ! -d "$repo_dir/realtime_ios_registration" ]]; then
  echo "iSmileNet repo root not found (expected realtime_ios_registration/ in $repo_dir); set AURAFIT_REPO_DIR" >&2
  exit 2
fi
cd "$repo_dir"

if [[ "${1:-}" == "--background" ]]; then
  gpu="${CUDA_VISIBLE_DEVICES:-0}"
  log_path="${COMBINEDTRAIN_BACKGROUND_LOG:-$repo_dir/combined_train_gpu${gpu}.log}"
  pid_path="${COMBINEDTRAIN_PID_FILE:-$repo_dir/combined_train_gpu${gpu}.pid}"
  if [[ -f "$pid_path" ]] && kill -0 "$(<"$pid_path")" 2>/dev/null; then
    echo "combined_train.sh is already running: PID $(<"$pid_path")" >&2
    exit 1
  fi
  nohup setsid env CUDA_VISIBLE_DEVICES="$gpu" \
    COMBINEDTRAIN_BACKGROUND_LOG="$log_path" COMBINEDTRAIN_PID_FILE="$pid_path" \
    "$script_dir/combined_train.sh" --foreground >>"$log_path" 2>&1 </dev/null &
  pid=$!
  echo "$pid" >"$pid_path"
  echo "started PID $pid on physical GPU $gpu"
  echo "log: $log_path"
  exit 0
fi

if [[ "${1:-}" != "" && "${1:-}" != "--foreground" ]]; then
  echo "usage: $0 [--background|--foreground]" >&2
  exit 2
fi

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

# -----------------------------------------------------------------------
# Retrain over EVERYTHING combined: the original 182-scan Fullarch_num_type
# set + the 13 real new_patients2026 scans (datagen_train5.sh) + the 31
# synthetic cross-patient pairs (cross_train.sh) = 226 scans/pairs. Requires
# all three data-generation pipelines to have already completed (this
# script does not generate frames itself, only merges + retrains). Coarse
# (N1 FDI-RANSAC) stays frozen; the refine model continues from
# REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50/model_best.pt via init_from.
# -----------------------------------------------------------------------

orig_mesh_dir="${COMBINEDTRAIN_ORIG_MESH_DIR:-/data1/jooyonglee/teeth_segmentation3d/Medit_AI/3D_numbering_data/Fullarch_num_type}"
orig_dataset_out="${COMBINEDTRAIN_ORIG_DATASET_OUT:-/data1/jooyonglee/smile_design_picture/aurafit/dataset_out_dual}"
orig_split_manifest="${COMBINEDTRAIN_ORIG_SPLIT_MANIFEST:-realtime_ios_registration/experiments/CANON_N1_FDI_RANSAC_R18/split_manifest.json}"

newpat_mesh_dir="${COMBINEDTRAIN_NEWPAT_MESH_DIR:-/data1/jooyonglee/teeth_segmentation3d/Medit_AI/3D_numbering_data/new_patients_2026_normalized}"
newpat_dataset_out="${COMBINEDTRAIN_NEWPAT_DATASET_OUT:-/data1/jooyonglee/smile_design_picture/aurafit/dataset_out_dual2}"
newpat_split_manifest="${COMBINEDTRAIN_NEWPAT_SPLIT_MANIFEST:-realtime_ios_registration/experiments/REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50_FT_NEWPATIENTS2026/split_manifest.json}"

cross_mesh_dir="${COMBINEDTRAIN_CROSS_MESH_DIR:-/data1/jooyonglee/teeth_segmentation3d/Medit_AI/3D_numbering_data/cross_patient_normalized}"
cross_dataset_out="${COMBINEDTRAIN_CROSS_DATASET_OUT:-/data1/jooyonglee/smile_design_picture/aurafit/cross_dual}"
cross_split_manifest="${COMBINEDTRAIN_CROSS_SPLIT_MANIFEST:-realtime_ios_registration/experiments/REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50_FT_CROSSPATIENT/split_manifest.json}"

combined_mesh_dir="${COMBINEDTRAIN_MESH_DIR:-/data1/jooyonglee/teeth_segmentation3d/Medit_AI/3D_numbering_data/combined_mesh_normalized}"
combined_dataset_out="${COMBINEDTRAIN_DATASET_OUT:-/data1/jooyonglee/smile_design_picture/aurafit/combined_dual}"
ft_config="${COMBINEDTRAIN_FT_CONFIG:-realtime_ios_registration/configs/exp/refine_pose_k_n1_finetune_combined_all226.yaml}"
ft_run_name="${COMBINEDTRAIN_FT_RUN_NAME:-REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50_ALL226}"
ft_epochs="${COMBINEDTRAIN_FT_EPOCHS:-150}"
start_stage="${COMBINEDTRAIN_START_STAGE:-auto}"

if [[ ! "$start_stage" =~ ^(auto|1|2|3)$ ]]; then
  echo "COMBINEDTRAIN_START_STAGE must be auto, 1, 2, or 3" >&2
  exit 2
fi

ft_run_dir="realtime_ios_registration/experiments/$ft_run_name"
ft_log="$ft_run_dir/log.jsonl"
ft_split_manifest="$ft_run_dir/split_manifest.json"

for manifest in "$orig_split_manifest" "$newpat_split_manifest" "$cross_split_manifest"; do
  if [[ ! -f "$manifest" ]]; then
    echo "missing prerequisite split manifest: $manifest" >&2
    echo "(run datagen_train5.sh / cross_train.sh's data-generation stages first)" >&2
    exit 1
  fi
done

stage1_done() { [[ -d "$combined_mesh_dir" && -d "$combined_dataset_out/frames" ]]; }
stage2_done() { [[ -f "$ft_split_manifest" ]]; }
stage3_done() { [[ -f "$ft_log" ]] && grep -q '"event": "done"' "$ft_log"; }

if [[ "$start_stage" == "auto" ]]; then
  if stage3_done; then start_stage=4
  elif stage2_done; then start_stage=3
  elif stage1_done; then start_stage=2
  else start_stage=1
  fi
fi

if (( start_stage <= 1 )); then
  echo "[1/3] merge mesh + frame dirs from all three sources (symlinks, no copying)"
  python realtime_ios_registration/scripts/merge_dataset_roots.py \
    --mesh_dir "$orig_mesh_dir" --mesh_dir "$newpat_mesh_dir" --mesh_dir "$cross_mesh_dir" \
    --dataset_out "$orig_dataset_out" --dataset_out "$newpat_dataset_out" --dataset_out "$cross_dataset_out" \
    --out_mesh_dir "$combined_mesh_dir" --out_dataset_out "$combined_dataset_out"
fi

if (( start_stage <= 2 )); then
  echo "[2/3] build combined split manifest (182 original + 13 new_patients2026 + 31 cross-patient)"
  mkdir -p "$ft_run_dir"
  python realtime_ios_registration/scripts/build_combined_split_manifest.py \
    --source_manifest "$orig_split_manifest" \
    --source_manifest "$newpat_split_manifest" \
    --source_manifest "$cross_split_manifest" \
    --combined_dataset_out "$combined_dataset_out" \
    --val_frac 0.2 --seed 0 \
    --out "$ft_split_manifest"
fi

if (( start_stage <= 3 )); then
  python3 - <<'PY'
import sys
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    print("CUDA is unavailable after applying CUDA_VISIBLE_DEVICES; refusing CPU fallback.", file=sys.stderr)
    raise SystemExit(3)
print(f"CUDA preflight: {torch.cuda.get_device_name(0)}", flush=True)
PY
  echo "[3/3] retrain Pose+K refinement on all 226 scans/pairs combined"
  python realtime_ios_registration/scripts/train_refine_pose_k.py \
    --config "$ft_config" --epochs "$ft_epochs" --resume
fi

echo "combined_train.sh complete. fine-tuned weights: $ft_run_dir/model_best.pt"
