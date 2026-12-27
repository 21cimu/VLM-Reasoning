#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash run.sh {prepare|prepare-full|smoke|dev|suite|full_23hop|full|mock_demo} [ablation_or_suite_list]

Modes:
  prepare       Stage & verify VLM + Depth + MultihopSpatial frozen 200-Q dev assets (works without GPU)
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
  VLM_ROOT_DIR=/home/ubuntu/vLM-reasoning   (workspace root for runs/)
  VLM_GPU_COUNT=4                           (max GPUs to shard across)
  RESUME_DIR=/path/to/existing/result_dir   (resume an interrupted run/suite)
  OFFLINE_ONLY=1                            (never contact HF; require pre-staged assets)
  SKIP_PIP_INSTALL=1                        (use pre-installed PYTHON_BIN as-is)
  LABLLM_AUTO_STOP=1                        (if labllm exists: stop before run & restart on exit)
EOF
}

mode="${1:-}"
second_arg="${2:-}"
case "$mode" in
  prepare|prepare-full|smoke|dev|suite|full_23hop|full|mock_demo) ;;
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
if [[ "$mode" != prepare && "$mode" != prepare-full ]]; then
  "$python" "$experiment/eval_hsgg_evpv.py" --check-devices
fi

# 6. Stage & verify pinned dataset, VLM weights, depth weights, and frozen question manifest
model_preset="${MODEL_PRESET:-qwen3-4b}"
resolved_json="$run_dir/resolved_assets.json"
prep_args=(
  --mode "$mode"
  --run-dir "$run_dir"
  --base-multihop-run "$base_multihop_run"
  --model-preset "$model_preset"
  --seed "${DEV_SEED:-20261227}"
  --dev-limit "${DEV_LIMIT:-200}"
  --smoke-limit "${SMOKE_LIMIT:-5}"
  --resolved-env-out "$resolved_json"
)
if [[ -n "${MODEL_PATH:-}" ]]; then prep_args+=(--model-path "$MODEL_PATH"); fi
if [[ -n "${DEPTH_MODEL:-}" ]]; then prep_args+=(--depth-model "$DEPTH_MODEL"); fi
if [[ -n "${DATA_DIR:-}" ]]; then prep_args+=(--data-dir "$DATA_DIR"); fi
if [[ "${NO_DEPTH:-0}" == "1" ]]; then prep_args+=(--no-depth); fi
if [[ "${OFFLINE_ONLY:-0}" == "1" ]]; then prep_args+=(--offline-only); fi

"$python" -u "$experiment/prepare_assets.py" "${prep_args[@]}"

if [[ "$mode" == prepare || "$mode" == prepare-full ]]; then
  printf 'HSGG + EVPV assets verified at %s. Attach GPU and run smoke / dev / suite.\n' "$PWD"
  exit 0
fi

read_resolved() {
  "$python" -c "import json, sys; print(json.loads(open(sys.argv[1]).read())[sys.argv[2]])" "$resolved_json" "$1"
}

resolved_data_dir="$(read_resolved RESOLVED_DATA_DIR)"
resolved_manifest="$(read_resolved RESOLVED_MANIFEST)"
resolved_model_path="$(read_resolved RESOLVED_MODEL_PATH)"
resolved_depth_path="$(read_resolved RESOLVED_DEPTH_PATH)"
expected_rows="$(read_resolved EXPECTED_ROWS)"
data_revision="$(read_resolved DATA_REVISION)"

# Optional labllm cooperation on shared laboratory GPU servers
if [[ "${LABLLM_AUTO_STOP:-0}" == "1" ]] && command -v labllm >/dev/null 2>&1; then
  labllm stop "${LABLLM_STOP_HOURS:-12}" || true
  trap 'labllm start || true' EXIT
fi

# 7. Create or reuse output directory + write versions.tsv provenance
stamp="$(TZ=Asia/Hong_Kong date +%Y%m%d-%H%M%S)"
if [[ -n "${RESUME_DIR:-}" ]]; then
  output_dir="$RESUME_DIR"
  mkdir -p "$output_dir"
else
  tag="$mode"
  if [[ "$mode" != suite && -n "$second_arg" ]]; then tag="${mode}-${second_arg}"; fi
  output_dir="$(mktemp -d "$PWD/results/${tag}-${model_preset}-${stamp}-XXXXXX")"
fi
printf 'Result directory: %s\n' "$output_dir"

git_rev="$(git -C "$experiment" rev-parse HEAD 2>/dev/null || printf 'uncommitted')"
{
  printf 'experiment_code\t%s\n' "$git_rev"
  printf 'model_preset\t%s\n' "$model_preset"
  printf 'model_path\t%s\n' "$resolved_model_path"
  printf 'depth_path\t%s\n' "${resolved_depth_path:-DISABLED}"
  printf 'data_dir\t%s\n' "$resolved_data_dir"
  printf 'data_revision\t%s\n' "$data_revision"
  printf 'manifest\t%s\n' "$resolved_manifest"
  printf 'mode\t%s\n' "$mode"
  printf 'arg2\t%s\n' "${second_arg:-default}"
  printf 'expected_rows\t%s\n' "$expected_rows"
} > "$output_dir/versions.tsv"

# 8. Strictly offline GPU inference with crash-safe resume
eval_args=(
  --mode "$mode"
  --data-dir "$resolved_data_dir"
  --manifest "$resolved_manifest"
  --model-path "$resolved_model_path"
  --output-dir "$output_dir"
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
if [[ "$mode" == suite ]]; then
  if [[ -n "$second_arg" ]]; then
    eval_args+=(--suite-ablations "$second_arg")
  elif [[ -n "${ABLATIONS:-}" ]]; then
    eval_args+=(--suite-ablations "$ABLATIONS")
  fi
else
  eval_args+=(--ablation "${second_arg:-full}")
fi

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$python" -u "$experiment/eval_hsgg_evpv.py" \
  "${eval_args[@]}" 2>&1 | tee -a "$output_dir/console.log"
