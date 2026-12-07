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
  log_path="${DATAGEN5_BACKGROUND_LOG:-$repo_dir/datagen_train5_gpu${gpu}.log}"
  pid_path="${DATAGEN5_PID_FILE:-$repo_dir/datagen_train5_gpu${gpu}.pid}"
  if [[ -f "$pid_path" ]] && kill -0 "$(<"$pid_path")" 2>/dev/null; then
    echo "datagen_train5.sh is already running: PID $(<"$pid_path")" >&2
    exit 1
  fi
  nohup setsid env CUDA_VISIBLE_DEVICES="$gpu" \
    DATAGEN5_BACKGROUND_LOG="$log_path" DATAGEN5_PID_FILE="$pid_path" \
    "$script_dir/datagen_train5.sh" --foreground >>"$log_path" 2>&1 </dev/null &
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
# New raw patient batches (different filename convention than
# Fullarch_num_type) -> normalized <id>_{upper,lower}.vtp mesh dir -> Stage-4
# synthetic frames (dataset_out_dual2) -> fine-tune the current best Pose+K
# refinement model (REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50) on them.
# Coarse (N1 FDI-RANSAC) stays frozen and untouched throughout.
# -----------------------------------------------------------------------

raw_root="${DATAGEN5_RAW_ROOT:-/data1/jooyonglee/teeth_segmentation3d/Medit_AI/3D_numbering_data}"
mesh_dir="${DATAGEN5_MESH_DIR:-$raw_root/new_patients_2026_normalized}"
dataset_out="${DATAGEN5_DATASET_OUT:-/data1/jooyonglee/smile_design_picture/aurafit/dataset_out_dual2}"
min_fdi_per_arch="${DATAGEN5_MIN_FDI_PER_ARCH:-11}"
smoke_frames="${DATAGEN5_SMOKE_FRAMES:-6}"
frames_per_scan="${DATAGEN5_FRAMES_PER_SCAN:-150}"
# Picked for source diversity (one ex-sample_0722, one ex-sample2026) and
# arch completeness (16/16 and 14/14 FDI teeth); everything else trains.
# 34g34e3 and 34g34e3prel share the same patient's upper arch (regular vs.
# preop lower only) so they must stay on the SAME side of the split --
# both are left in train here.
unseen_scans="${DATAGEN5_UNSEEN_SCANS:-lvg1vy5,e9p982x}"
ft_config="${DATAGEN5_FT_CONFIG:-realtime_ios_registration/configs/exp/refine_pose_k_n1_finetune_newpatients2026.yaml}"
ft_run_name="${DATAGEN5_FT_RUN_NAME:-REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50_FT_NEWPATIENTS2026}"
ft_epochs="${DATAGEN5_FT_EPOCHS:-100}"
start_stage="${DATAGEN5_START_STAGE:-auto}"

if [[ ! "$start_stage" =~ ^(auto|1|2|3|4|5)$ ]]; then
  echo "DATAGEN5_START_STAGE must be auto, 1, 2, 3, 4, or 5" >&2
  exit 2
fi

ids_file="$mesh_dir/new_scan_ids.txt"
ft_run_dir="realtime_ios_registration/experiments/$ft_run_name"
ft_log="$ft_run_dir/log.jsonl"
ft_split_manifest="$ft_run_dir/split_manifest.json"

stage1_done() { [[ -f "$ids_file" ]]; }
stage2_done() { [[ -f "$repo_dir/.datagen_train5_smoke_ok" ]]; }
stage3_done() {
  [[ -f "$ids_file" ]] || return 1
  while IFS= read -r sid; do
    [[ -z "$sid" ]] && continue
    local frame_dir="$dataset_out/frames/${sid}_dual"
    local n
    n=$(ls "$frame_dir" 2>/dev/null | grep -c '_rgb\.png$' || echo 0)
    (( n >= frames_per_scan )) || return 1
  done < "$ids_file"
  return 0
}
stage4_done() { [[ -f "$ft_split_manifest" ]]; }
stage5_done() { [[ -f "$ft_log" ]] && grep -q '"event": "done"' "$ft_log"; }

if [[ "$start_stage" == "auto" ]]; then
  if stage5_done; then start_stage=6
  elif stage4_done; then start_stage=5
  elif stage3_done; then start_stage=4
  elif stage2_done; then start_stage=3
  elif stage1_done; then start_stage=2
  else start_stage=1
  fi
fi

if (( start_stage <= 1 )); then
  echo "[1/5] normalize new raw scan sources -> $mesh_dir"
  python realtime_ios_registration/scripts/normalize_new_scan_sources.py \
    --source "$raw_root/sample_0722:true" \
    --source "$raw_root/sample2026/dataset_teeth_seg_3d_type_dataset" \
    --failed_dir "$raw_root/failed" \
    --target_dir "$mesh_dir" \
    --min_fdi_per_arch "$min_fdi_per_arch"
fi

if (( start_stage <= 2 )); then
  echo "[2/5] smoke test: render $smoke_frames frames/scan, confirm it looks right"
  python realtime_ios_registration/scripts/generate_dataset_dual_for_scans.py \
    --mesh_dataset_dir "$mesh_dir" \
    --scan_ids_file "$ids_file" \
    --frames_per_scan "$smoke_frames" \
    --out_dir "$dataset_out" \
    --geom_aug --io_workers 2
  echo "[2/5] smoke test frames written under $dataset_out/frames/<scan_id>_dual/ --"
  echo "      inspect a few *_rgb.png/*_edge.png before trusting the full run."
  touch "$repo_dir/.datagen_train5_smoke_ok"
fi

if (( start_stage <= 3 )); then
  echo "[3/5] full synthetic data generation ($frames_per_scan frames/scan)"
  python realtime_ios_registration/scripts/generate_dataset_dual_for_scans.py \
    --mesh_dataset_dir "$mesh_dir" \
    --scan_ids_file "$ids_file" \
    --frames_per_scan "$frames_per_scan" \
    --out_dir "$dataset_out" \
    --geom_aug --io_workers 2
fi

if (( start_stage <= 4 )); then
  echo "[4/5] build fine-tune split manifest (unseen: $unseen_scans)"
  all_ids="$(tr '\n' ',' < "$ids_file" | sed 's/,$//')"
  train_scans="$(python - "$all_ids" "$unseen_scans" <<'PY'
import sys
all_ids = [s for s in sys.argv[1].split(",") if s]
unseen = set(sys.argv[2].split(","))
print(",".join(s for s in all_ids if s not in unseen))
PY
)"
  mkdir -p "$ft_run_dir"
  python realtime_ios_registration/scripts/build_split_manifest.py \
    --dataset_out "$dataset_out" \
    --train_scans "$train_scans" \
    --unseen_scans "$unseen_scans" \
    --val_frac 0.2 --seed 0 \
    --out "$ft_split_manifest"
fi

if (( start_stage <= 5 )); then
  python - <<'PY'
import sys
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    print("CUDA is unavailable after applying CUDA_VISIBLE_DEVICES; refusing CPU fallback.", file=sys.stderr)
    raise SystemExit(3)
print(f"CUDA preflight: {torch.cuda.get_device_name(0)}", flush=True)
PY
  echo "[5/5] fine-tune Pose+K refinement on the new patient batch"
  python realtime_ios_registration/scripts/train_refine_pose_k.py \
    --config "$ft_config" --epochs "$ft_epochs" --resume
fi

echo "datagen_train5.sh complete. fine-tuned weights: $ft_run_dir/model_best.pt"
