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
  log_path="${CROSSTRAIN_BACKGROUND_LOG:-$repo_dir/cross_train_gpu${gpu}.log}"
  pid_path="${CROSSTRAIN_PID_FILE:-$repo_dir/cross_train_gpu${gpu}.pid}"
  if [[ -f "$pid_path" ]] && kill -0 "$(<"$pid_path")" 2>/dev/null; then
    echo "cross_train.sh is already running: PID $(<"$pid_path")" >&2
    exit 1
  fi
  nohup setsid env CUDA_VISIBLE_DEVICES="$gpu" \
    CROSSTRAIN_BACKGROUND_LOG="$log_path" CROSSTRAIN_PID_FILE="$pid_path" \
    "$script_dir/cross_train.sh" --foreground >>"$log_path" 2>&1 </dev/null &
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
# Cross-patient synthetic data: pair an upper-only scan from one patient
# with a lower-only scan from a DIFFERENT patient (no same-patient opposite
# arch exists for either -- see select_cross_patient_pairs.py), combined via
# template-based occlusal alignment (prototype_cross_patient_pair.py, the
# same FDI-RANSAC mechanism as N1 canonicalization) instead of a real raw
# bite registration. Materialized as real <pair_id>_{upper,lower}.vtp files
# (build_cross_patient_meshes.py) so the rest of the pipeline -- Stage-4
# frame generation, split manifest, fine-tuning -- runs completely
# unmodified, exactly as for any real scan_id.
#
# Fine-tunes from the ORIGINAL best model
# (REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50/model_best.pt), not chained
# after the separate real-new-patient fine-tune in datagen_train5.sh (that
# one may not have been run yet). Coarse (N1 FDI-RANSAC) stays frozen.
# -----------------------------------------------------------------------

raw_root="${CROSSTRAIN_RAW_ROOT:-/data1/jooyonglee/teeth_segmentation3d/Medit_AI/3D_numbering_data}"
pairs_dir="${CROSSTRAIN_PAIRS_DIR:-$raw_root/cross_patient_pairs}"
mesh_dir="${CROSSTRAIN_MESH_DIR:-$raw_root/cross_patient_normalized}"
dataset_out="${CROSSTRAIN_DATASET_OUT:-/data1/jooyonglee/smile_design_picture/aurafit/cross_dual}"
min_fdi_per_arch="${CROSSTRAIN_MIN_FDI_PER_ARCH:-11}"
smoke_frames="${CROSSTRAIN_SMOKE_FRAMES:-6}"
frames_per_scan="${CROSSTRAIN_FRAMES_PER_SCAN:-150}"
# 4 of 31 pairs (~13%), spread across the sorted pair-id list for source
# diversity; each pair's upper/lower scan is used in exactly one pair
# (1:1 random assignment, see select_cross_patient_pairs.py), so holding
# these out costs no other pair any data.
unseen_pairs="${CROSSTRAIN_UNSEEN_PAIRS:-3e0e3x3_x_5j9d4lp,8q4v6e6_x_3enrq4v,l9n94vd_x_q8jvr8p,v8p8qy4_x_k64y3z0}"
ft_config="${CROSSTRAIN_FT_CONFIG:-realtime_ios_registration/configs/exp/refine_pose_k_n1_finetune_crosspatient.yaml}"
ft_run_name="${CROSSTRAIN_FT_RUN_NAME:-REFINE_POSE_K_CANON_N1_FDI_R18_LIP_AUG_P50_FT_CROSSPATIENT}"
ft_epochs="${CROSSTRAIN_FT_EPOCHS:-100}"
start_stage="${CROSSTRAIN_START_STAGE:-auto}"

if [[ ! "$start_stage" =~ ^(auto|1|2|3|4|5|6)$ ]]; then
  echo "CROSSTRAIN_START_STAGE must be auto, 1, 2, 3, 4, 5, or 6" >&2
  exit 2
fi

pairs_json="$pairs_dir/cross_pairs.json"
ids_file="$mesh_dir/cross_pair_ids.txt"
ft_run_dir="realtime_ios_registration/experiments/$ft_run_name"
ft_log="$ft_run_dir/log.jsonl"
ft_split_manifest="$ft_run_dir/split_manifest.json"

stage1_done() { [[ -f "$pairs_json" ]]; }
stage2_done() {
  [[ -f "$pairs_json" ]] || return 1
  python3 - "$pairs_json" "$mesh_dir" <<'PY'
import json, os.path as op, sys
pairs = json.load(open(sys.argv[1]))["pairs"]
mesh_dir = sys.argv[2]
missing = [p for p in pairs if not (op.exists(op.join(mesh_dir, f"{p}_upper.vtp"))
                                    and op.exists(op.join(mesh_dir, f"{p}_lower.vtp")))]
sys.exit(1 if missing else 0)
PY
}
stage3_done() { [[ -f "$repo_dir/.cross_train_smoke_ok" ]]; }
stage4_done() {
  [[ -f "$ids_file" ]] || return 1
  while IFS= read -r pid; do
    [[ -z "$pid" ]] && continue
    local frame_dir="$dataset_out/frames/${pid}_dual"
    local n
    n=$(ls "$frame_dir" 2>/dev/null | grep -c '_rgb\.png$' || echo 0)
    (( n >= frames_per_scan )) || return 1
  done < "$ids_file"
  return 0
}
stage5_done() { [[ -f "$ft_split_manifest" ]]; }
stage6_done() { [[ -f "$ft_log" ]] && grep -q '"event": "done"' "$ft_log"; }

if [[ "$start_stage" == "auto" ]]; then
  if stage6_done; then start_stage=7
  elif stage5_done; then start_stage=6
  elif stage4_done; then start_stage=5
  elif stage3_done; then start_stage=4
  elif stage2_done; then start_stage=3
  elif stage1_done; then start_stage=2
  else start_stage=1
  fi
fi

if (( start_stage <= 1 )); then
  echo "[1/6] select cross-patient pairs (upper-only x lower-only, >= $min_fdi_per_arch FDI/arch)"
  python realtime_ios_registration/scripts/select_cross_patient_pairs.py \
    --source "$raw_root/sample_0722:true" \
    --source "$raw_root/sample2026/dataset_teeth_seg_3d_type_dataset" \
    --failed_dir "$raw_root/failed" \
    --min_fdi_per_arch "$min_fdi_per_arch" \
    --out "$pairs_json" --seed 0
fi

if (( start_stage <= 2 )); then
  echo "[2/6] materialize template-aligned <pair_id>_{upper,lower}.vtp -> $mesh_dir"
  python realtime_ios_registration/scripts/build_cross_patient_meshes.py \
    --pairs_manifest "$pairs_json" --out_dir "$mesh_dir"
fi

if (( start_stage <= 3 )); then
  echo "[3/6] smoke test: render $smoke_frames frames/pair, confirm it looks right"
  python realtime_ios_registration/scripts/generate_dataset_dual_for_scans.py \
    --mesh_dataset_dir "$mesh_dir" \
    --scan_ids_file "$ids_file" \
    --frames_per_scan "$smoke_frames" \
    --out_dir "$dataset_out" \
    --geom_aug --io_workers 2
  echo "[3/6] smoke test frames written under $dataset_out/frames/<pair_id>_dual/ --"
  echo "      inspect a few *_rgb.png before trusting the full run."
  touch "$repo_dir/.cross_train_smoke_ok"
fi

if (( start_stage <= 4 )); then
  echo "[4/6] full synthetic data generation ($frames_per_scan frames/pair)"
  python realtime_ios_registration/scripts/generate_dataset_dual_for_scans.py \
    --mesh_dataset_dir "$mesh_dir" \
    --scan_ids_file "$ids_file" \
    --frames_per_scan "$frames_per_scan" \
    --out_dir "$dataset_out" \
    --geom_aug --io_workers 2
fi

if (( start_stage <= 5 )); then
  echo "[5/6] build fine-tune split manifest (unseen: $unseen_pairs)"
  all_ids="$(tr '\n' ',' < "$ids_file" | sed 's/,$//')"
  train_pairs="$(python3 - "$all_ids" "$unseen_pairs" <<'PY'
import sys
all_ids = [s for s in sys.argv[1].split(",") if s]
unseen = set(sys.argv[2].split(","))
print(",".join(s for s in all_ids if s not in unseen))
PY
)"
  mkdir -p "$ft_run_dir"
  python realtime_ios_registration/scripts/build_split_manifest.py \
    --dataset_out "$dataset_out" \
    --train_scans "$train_pairs" \
    --unseen_scans "$unseen_pairs" \
    --val_frac 0.2 --seed 0 \
    --out "$ft_split_manifest"
fi

if (( start_stage <= 6 )); then
  python3 - <<'PY'
import sys
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    print("CUDA is unavailable after applying CUDA_VISIBLE_DEVICES; refusing CPU fallback.", file=sys.stderr)
    raise SystemExit(3)
print(f"CUDA preflight: {torch.cuda.get_device_name(0)}", flush=True)
PY
  echo "[6/6] fine-tune Pose+K refinement on cross-patient pairs"
  python realtime_ios_registration/scripts/train_refine_pose_k.py \
    --config "$ft_config" --epochs "$ft_epochs" --resume
fi

echo "cross_train.sh complete. fine-tuned weights: $ft_run_dir/model_best.pt"
