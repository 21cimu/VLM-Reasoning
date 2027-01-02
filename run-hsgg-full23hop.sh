#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash run-hsgg-full23hop.sh [options]

One-command launcher for the HSGG + EVPV full 2-Hop/3-Hop (3,000-question) dual-backbone main table:
  Step 1) Pull latest hsgg-evpv code from origin (unless SKIP_GIT_PULL=1)
  Step 2) Stage & verify qwen3-4b + mhs-4b + Depth-Anything-V2 + all 3,000 2/3-Hop images
          (automatically reuses runs/multihopspatial/benchmark if already downloaded)
  Step 3) Run 5-Q smoke gate -> Qwen3-4B (3,000Q baseline_only,full) -> mhs-4b (3,000Q baseline_only,full)
          -> auto-generate ALL_SUMMARY.md and lightweight .tar.gz handback archive

Options:
  --prepare-only      Only download/verify dataset images and model weights (no GPU needed)
  --offline           Skip online downloads (OFFLINE_ONLY=1); require pre-staged assets
  --qwen-only         Run only Qwen3-4B (3,000Q baseline_only + full; ~7.6h on 4x3090)
  --mhs-only          Run only mhs-4b (3,000Q baseline_only + full; ~7.7h on 4x3090)
  --resume <DIR>      Resume cleanly from an interrupted results/all-... directory
  -h, --help          Show this help message

Optional environment variables:
  VLM_ROOT_DIR=/home/ubuntu/vLM-reasoning   Workspace root for repo/ and runs/
  VLM_GPU_COUNT=4                           Number of GPUs to shard across
  VLM_SHARD_STAGGER_SEC=30                  Delay between GPU shard launches (default: 30)
  LABLLM_AUTO_STOP=1                        Stop/restart labllm around the run
  LABLLM_STOP_HOURS=24                      labllm stop duration (default: 24)
  SKIP_GIT_PULL=1                           Use local checkout as-is without git fetch/pull
EOF
}

prepare_only=0
offline_mode="${OFFLINE_ONLY:-0}"
qwen_only=0
mhs_only=0
resume_dir="${RESUME_DIR:-}"

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --prepare-only) prepare_only=1; shift ;;
    --offline) offline_mode=1; shift ;;
    --qwen-only) qwen_only=1; shift ;;
    --mhs-only) mhs_only=1; shift ;;
    --resume)
      if [[ "$#" -lt 2 ]]; then
        printf 'Error: --resume requires a directory path.\n' >&2
        exit 2
      fi
      resume_dir="$2"
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    *)
      printf 'Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$qwen_only" == "1" && "$mhs_only" == "1" ]]; then
  printf 'Error: --qwen-only and --mhs-only cannot be used together.\n' >&2
  exit 2
fi

remote="${VLM_REPO_REMOTE:-https://github.com/21cimu/VLM-Reasoning.git}"
branch="${VLM_REPO_BRANCH:-hsgg-evpv}"
export VLM_ROOT_DIR="${VLM_ROOT_DIR:-/home/ubuntu/vLM-reasoning}"
checkout="${VLM_REPO_DIR:-$VLM_ROOT_DIR/repo}"
mkdir -p "$(dirname -- "$checkout")"

if [[ "${SKIP_GIT_PULL:-0}" != "1" ]]; then
  if [[ -e "$checkout/.git" ]]; then
    if [[ "$(git -C "$checkout" remote get-url origin)" != "$remote" ]]; then
      printf 'Expected origin %s at %s\n' "$remote" "$checkout" >&2
      exit 1
    fi
    git -C "$checkout" diff --quiet HEAD -- || {
      printf 'Tracked files have local changes in %s\n' "$checkout" >&2
      exit 1
    }
    git -C "$checkout" fetch origin "$branch"
    if [[ "$(git -C "$checkout" branch --show-current)" != "$branch" ]]; then
      git -C "$checkout" checkout -B "$branch" "origin/$branch"
    else
      git -C "$checkout" pull --ff-only origin "$branch"
    fi
  else
    git clone --branch "$branch" "$remote" "$checkout"
  fi
fi

runner="$checkout/experiments/hsgg_evpv/run.sh"
if [[ ! -f "$runner" ]]; then
  printf 'Runner script not found: %s\n' "$runner" >&2
  exit 1
fi

export DEV_LIMIT="${DEV_LIMIT:-3000}"
export ABLATIONS="${ABLATIONS:-baseline_only,full}"
export MHS_ABLATIONS="${MHS_ABLATIONS:-baseline_only,full}"
export VLM_SHARD_STAGGER_SEC="${VLM_SHARD_STAGGER_SEC:-30}"
export LABLLM_STOP_HOURS="${LABLLM_STOP_HOURS:-24}"
export OFFLINE_ONLY="$offline_mode"

if [[ "$qwen_only" == "1" ]]; then
  export MODEL_PRESET="${MODEL_PRESET:-qwen3-4b}"
  export SKIP_MHS_4B=1
elif [[ "$mhs_only" == "1" ]]; then
  export MODEL_PRESET="mhs-4b"
  export SKIP_MHS_4B=1
fi

if [[ -n "$resume_dir" ]]; then
  export RESUME_DIR="$resume_dir"
fi

# Step 1: Stage & verify all 3,000 2/3-Hop dataset images + dual-backbone weights
if [[ "$prepare_only" == "1" ]]; then
  printf '=== [Prepare Only] Staging 3,000-Q 2/3-Hop images and models (SKIP_MHS_4B=%s) ===\n' "${SKIP_MHS_4B:-0}"
  exec bash "$runner" prepare-all
fi

if [[ "$OFFLINE_ONLY" != "1" ]]; then
  printf '=== [Step 1/2] Checking & staging 3,000-Q 2/3-Hop images and models ===\n'
  bash "$runner" prepare-all
fi

# Step 2: Run full 3,000-Q dual-backbone main table + auto-pack ALL_SUMMARY.md & .tar.gz
printf '=== [Step 2/2] Running HSGG + EVPV 3,000-Q full_23hop main table (OFFLINE_ONLY=%s) ===\n' "$OFFLINE_ONLY"
exec bash "$runner" all
