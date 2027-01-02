#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash run.sh {all|prepare|prepare-all|prepare-full|smoke|dev|suite|full_23hop|full|mock_demo} [ablation_or_suite_list]

Modes:
  all           ONE-COMMAND full experiment pipeline:
                  1) 5-Q smoke gate (qwen3-4b, fail-fast)
                  2) 200-Q 2-Hop/3-Hop 6-ablation main suite (qwen3-4b)
                  3) 200-Q strong-backbone suite (mhs-4b: baseline_only,full; set SKIP_MHS_4B=1 to skip)
                  4) Combined ALL_SUMMARY.md + lightweight .tar.gz archive ready to send back
  prepare       Stage & verify VLM + Depth + MultihopSpatial frozen 200-Q dev assets (works without GPU)
  prepare-all   Stage & verify BOTH qwen3-4b and mhs-4b + Depth + 200-Q dev assets (for offline 'all')
  prepare-full  Stage & verify VLM + Depth + all 4,500 MultihopSpatial images (works without GPU)
  smoke         Run 5 stratified 2-Hop/3-Hop questions to verify GPU/logits/depth/parsing
  dev           Run 200 stratified 2-Hop/3-Hop questions for one ablation (default: full)
  suite         Run all 6 planned ablations on the exact same 200-Q dev set + generate suite_summary.md
  full_23hop    Run all 3,000 2-Hop & 3-Hop questions (default ablation: full)
  full          Run all 4,500 MultihopSpatial questions (default ablation: full)
  mock_demo     Run pure-CPU mock pipeline verification (no GPU / no downloads)

Optional environment variables:
  MODEL_PRESET=qwen3-4b|mhs-4b|qwen2.5-7b   (default: qwen3-4b)
  MODEL_PATH=/abs/path/to/model             (overrides MODEL_PRESET)
  DEPTH_MODEL=depth-anything/Depth-Anything-V2-Small-hf | /abs/path
  NO_DEPTH=1                                (disable depth model)
  SKIP_MHS_4B=1                             (in 'all' mode: skip stage 3 mhs-4b comparison)
  MHS_ABLATIONS=baseline_only,full          (in 'all' mode: ablations for stage 3)
  VLM_ROOT_DIR=/home/ubuntu/vLM-reasoning   (workspace root for runs/)
  VLM_GPU_COUNT=4                           (max GPUs to shard across)
  VLM_SHARD_STAGGER_SEC=30                  (optional delay between GPU shard launches)
  RESUME_DIR=/path/to/existing/result_dir   (resume an interrupted run/suite/all)
  OFFLINE_ONLY=1                            (never contact HF; require pre-staged assets)
  SKIP_PIP_INSTALL=1                        (use pre-installed PYTHON_BIN as-is)
  LABLLM_AUTO_STOP=1                        (if labllm exists: stop before run & restart on exit)
EOF
}

mode="${1:-}"
second_arg="${2:-}"
case "$mode" in
  all|prepare|prepare-all|prepare-full|smoke|dev|suite|full_23hop|full|mock_demo) ;;
  --help|-h) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

experiment="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="${VLM_ROOT_DIR:-/home/ubuntu/vLM-reasoning}"
base_multihop_run="${VLM_BASE_RUN_DIR:-$root/runs/multihopspatial}"
run_dir="${VLM_HSGG_RUN_DIR:-$root/runs/hsgg_evpv}"
mkdir -p "$run_dir/results"
cd "$run_dir"

exec 9>.run.lock
flock -n 9 || { printf 'Another hsgg_evpv run is using %s\n' "$PWD" >&2; exit 1; }

export PIP_DISABLE_PIP_VERSION_CHECK=1

# 1. Resolve Python interpreter (prefer explicit PYTHON_BIN -> shared multihopspatial/.venv -> local .venv)
using_external_python=0
if [[ -n "${PYTHON_BIN:-}" ]]; then
  python="$PYTHON_BIN"
  using_external_python=1
elif [[ -x "$base_multihop_run/.venv/bin/python" ]]; then
  python="$base_multihop_run/.venv/bin/python"
else
  if [[ ! -x "$run_dir/.venv/bin/python" ]]; then
    "${BASE_PYTHON:-python3}" -m venv "$run_dir/.venv"
  fi
  python="$run_dir/.venv/bin/python"
fi

# 2. Fast offline-safe mock_demo path
if [[ "$mode" == mock_demo ]]; then
  ablation="${second_arg:-full}"
  if "$python" -c "import pytest" >/dev/null 2>&1; then
    "$python" -m pytest -q "$experiment/tests"
  fi
  out_dir="${RESUME_DIR:-$(mktemp -d "$PWD/results/mock_demo-${ablation}-$(TZ=Asia/Hong_Kong date +%Y%m%d-%H%M%S)-XXXXXX")}"
  "$python" -u "$experiment/eval_hsgg_evpv.py" --mode mock_demo --ablation "$ablation" --output-dir "$out_dir"
  exit 0
fi

# 3. Install pinned dependencies only in managed venv (never overwrite an explicit external PYTHON_BIN)
default_skip_pip="$using_external_python"
if [[ "${SKIP_PIP_INSTALL:-$default_skip_pip}" != "1" ]]; then
  if ! "$python" -c "import torch, torchvision" >/dev/null 2>&1; then
    "$python" -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
      --index-url https://download.pytorch.org/whl/cu128
  fi
  if ! "$python" -c "import transformers, accelerate, huggingface_hub, qwen_vl_utils, PIL, tqdm, numpy, pytest" >/dev/null 2>&1; then
    "$python" -m pip install -r "$experiment/requirements-eval.txt"
  fi
fi

# 4. Run fast offline unit tests (<1s) to verify installation integrity
if "$python" -c "import pytest" >/dev/null 2>&1; then
  "$python" -m pytest -q "$experiment/tests"
fi

# 5. Check CUDA availability before downloading/running GPU workloads
if [[ "$mode" != prepare && "$mode" != prepare-all && "$mode" != prepare-full ]]; then
  "$python" "$experiment/eval_hsgg_evpv.py" --check-devices
fi

resolved_json="$run_dir/resolved_assets.json"
git_rev="$(git -C "$experiment" rev-parse HEAD 2>/dev/null || printf 'uncommitted')"

read_resolved() {
  "$python" -c "import json, sys; print(json.loads(open(sys.argv[1]).read())[sys.argv[2]])" "$resolved_json" "$1"
}

stage_assets() {
  local stage_mode="$1"
  local stage_preset="$2"
  local stage_model_path="$3"
  local prep_args=(
    --mode "$stage_mode"
    --run-dir "$run_dir"
    --base-multihop-run "$base_multihop_run"
    --model-preset "$stage_preset"
    --seed "${DEV_SEED:-20261227}"
    --dev-limit "${DEV_LIMIT:-200}"
    --smoke-limit "${SMOKE_LIMIT:-5}"
    --resolved-env-out "$resolved_json"
  )
  if [[ -n "$stage_model_path" ]]; then prep_args+=(--model-path "$stage_model_path"); fi
  if [[ -n "${DEPTH_MODEL:-}" ]]; then prep_args+=(--depth-model "$DEPTH_MODEL"); fi
  if [[ -n "${DATA_DIR:-}" ]]; then prep_args+=(--data-dir "$DATA_DIR"); fi
  if [[ "${NO_DEPTH:-0}" == "1" ]]; then prep_args+=(--no-depth); fi
  if [[ "${OFFLINE_ONLY:-0}" == "1" ]]; then prep_args+=(--offline-only); fi
  "$python" -u "$experiment/prepare_assets.py" "${prep_args[@]}"
}

run_eval_stage() {
  local stage_mode="$1"
  local stage_preset="$2"
  local stage_model_path="$3"
  local stage_arg2="$4"
  local stage_out_dir="$5"

  stage_assets "$stage_mode" "$stage_preset" "$stage_model_path"

  local resolved_data_dir resolved_manifest resolved_model_path resolved_depth_path expected_rows data_revision
  resolved_data_dir="$(read_resolved RESOLVED_DATA_DIR)"
  resolved_manifest="$(read_resolved RESOLVED_MANIFEST)"
  resolved_model_path="$(read_resolved RESOLVED_MODEL_PATH)"
  resolved_depth_path="$(read_resolved RESOLVED_DEPTH_PATH)"
  expected_rows="$(read_resolved EXPECTED_ROWS)"
  data_revision="$(read_resolved DATA_REVISION)"

  mkdir -p "$stage_out_dir"
  {
    printf 'experiment_code\t%s\n' "$git_rev"
    printf 'model_preset\t%s\n' "$stage_preset"
    printf 'model_path\t%s\n' "$resolved_model_path"
    printf 'depth_path\t%s\n' "${resolved_depth_path:-DISABLED}"
    printf 'data_dir\t%s\n' "$resolved_data_dir"
    printf 'data_revision\t%s\n' "$data_revision"
    printf 'manifest\t%s\n' "$resolved_manifest"
    printf 'mode\t%s\n' "$stage_mode"
    printf 'arg2\t%s\n' "${stage_arg2:-default}"
    printf 'expected_rows\t%s\n' "$expected_rows"
  } > "$stage_out_dir/versions.tsv"

  local eval_args=(
    --mode "$stage_mode"
    --data-dir "$resolved_data_dir"
    --manifest "$resolved_manifest"
    --model-path "$resolved_model_path"
    --output-dir "$stage_out_dir"
    --resume
  )
  if [[ -n "$resolved_depth_path" ]]; then
    eval_args+=(--depth-model "$resolved_depth_path")
  else
    eval_args+=(--no-depth)
  fi
  if [[ "${USE_FLASH_ATTENTION:-0}" == "1" ]]; then
    eval_args+=(--flash-attention)
  fi
  if [[ "$stage_mode" == suite ]]; then
    if [[ -n "$stage_arg2" ]]; then
      eval_args+=(--suite-ablations "$stage_arg2")
    elif [[ -n "${ABLATIONS:-}" ]]; then
      eval_args+=(--suite-ablations "$ABLATIONS")
    fi
  else
    eval_args+=(--ablation "${stage_arg2:-full}")
  fi

  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$python" -u "$experiment/eval_hsgg_evpv.py" \
    "${eval_args[@]}" 2>&1 | tee -a "$stage_out_dir/console.log"
}

model_preset="${MODEL_PRESET:-qwen3-4b}"
model_path_override="${MODEL_PATH:-}"

# 6. Prepare-only modes (GPU-less asset staging & verification)
if [[ "$mode" == prepare || "$mode" == prepare-full ]]; then
  stage_assets "$mode" "$model_preset" "$model_path_override"
  printf 'HSGG + EVPV assets verified at %s. Attach GPU and run smoke / suite / all.\n' "$PWD"
  exit 0
fi
if [[ "$mode" == prepare-all ]]; then
  stage_assets prepare "$model_preset" "$model_path_override"
  if [[ "${SKIP_MHS_4B:-0}" != "1" ]]; then
    stage_assets prepare mhs-4b ""
  fi
  printf 'All HSGG + EVPV assets (qwen3-4b + mhs-4b + depth + %s-Q dev) verified at %s.\n' "${DEV_LIMIT:-200}" "$PWD"
  exit 0
fi

# Optional labllm cooperation on shared laboratory GPU servers (held across all stages)
if [[ "${LABLLM_AUTO_STOP:-0}" == "1" ]] && command -v labllm >/dev/null 2>&1; then
  labllm stop "${LABLLM_STOP_HOURS:-18}" || true
  trap 'labllm start || true' EXIT
fi

stamp="$(TZ=Asia/Hong_Kong date +%Y%m%d-%H%M%S)"

# 7. One-command full experiment mode: smoke -> main 6-ablation suite -> strong-backbone suite -> pack archive
if [[ "$mode" == all ]]; then
  if [[ -n "${RESUME_DIR:-}" ]]; then
    all_dir="$RESUME_DIR"
    mkdir -p "$all_dir"
  else
    all_dir="$(mktemp -d "$PWD/results/all-${stamp}-XXXXXX")"
  fi
  printf '=== HSGG + EVPV FULL PIPELINE ===\nMaster directory: %s\n' "$all_dir" | tee -a "$all_dir/master_console.log"
  {
    printf 'experiment_code\t%s\n' "$git_rev"
    printf 'primary_model_preset\t%s\n' "$model_preset"
    printf 'skip_mhs_4b\t%s\n' "${SKIP_MHS_4B:-0}"
    printf 'mhs_ablations\t%s\n' "${MHS_ABLATIONS:-baseline_only,full}"
    printf 'started_at\t%s\n' "$stamp"
  } > "$all_dir/versions.tsv"

  printf '\n[Stage 1/3] Running 5-question smoke gate (%s)...\n' "$model_preset" | tee -a "$all_dir/master_console.log"
  run_eval_stage smoke "$model_preset" "$model_path_override" full "$all_dir/01_smoke_qwen3_4b" \
    2>&1 | tee -a "$all_dir/master_console.log"

  printf '\n[Stage 2/3] Running %s-question main suite (%s)...\n' "${DEV_LIMIT:-200}" "$model_preset" | tee -a "$all_dir/master_console.log"
  run_eval_stage suite "$model_preset" "$model_path_override" "$second_arg" "$all_dir/02_suite_qwen3_4b" \
    2>&1 | tee -a "$all_dir/master_console.log"

  if [[ "${SKIP_MHS_4B:-0}" != "1" ]]; then
    printf '\n[Stage 3/3] Running %s-question strong-backbone comparison (mhs-4b)...\n' "${DEV_LIMIT:-200}" | tee -a "$all_dir/master_console.log"
    run_eval_stage suite mhs-4b "" "${MHS_ABLATIONS:-baseline_only,full}" "$all_dir/03_suite_mhs_4b" \
      2>&1 | tee -a "$all_dir/master_console.log"
  else
    printf '\n[Stage 3/3] Skipped mhs-4b comparison (SKIP_MHS_4B=1).\n' | tee -a "$all_dir/master_console.log"
  fi

  printf '\n[Final] Aggregating ALL_SUMMARY.md and packing handback archive...\n' | tee -a "$all_dir/master_console.log"
  "$python" -u "$experiment/eval_hsgg_evpv.py" --pack-all-dir "$all_dir" 2>&1 | tee -a "$all_dir/master_console.log"
  exit 0
fi

# 8. Single-mode execution (smoke / dev / suite / full_23hop / full)
if [[ -n "${RESUME_DIR:-}" ]]; then
  output_dir="$RESUME_DIR"
  mkdir -p "$output_dir"
else
  tag="$mode"
  if [[ "$mode" != suite && -n "$second_arg" ]]; then tag="${mode}-${second_arg}"; fi
  output_dir="$(mktemp -d "$PWD/results/${tag}-${model_preset}-${stamp}-XXXXXX")"
fi
printf 'Result directory: %s\n' "$output_dir"
run_eval_stage "$mode" "$model_preset" "$model_path_override" "$second_arg" "$output_dir"
