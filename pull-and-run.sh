#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash pull-and-run.sh multihopspatial {prepare|smoke|full}
  bash pull-and-run.sh hsgg_evpv {all|prepare|prepare-all|prepare-full|smoke|dev|suite|full_23hop|full|mock_demo} [ablation]
EOF
}

if [[ "$#" -eq 1 && ( "$1" == --help || "$1" == -h ) ]]; then
  usage
  exit 0
fi
if [[ "$#" -lt 2 || "$#" -gt 3 ]]; then
  usage >&2
  exit 2
fi

exp="$1"
mode="$2"
extra="${3:-}"

case "$exp" in
  multihopspatial)
    if [[ "$#" -ne 2 || ( "$mode" != prepare && "$mode" != smoke && "$mode" != full ) ]]; then
      usage >&2
      exit 2
    fi
    ;;
  hsgg_evpv)
    case "$mode" in
      all|prepare|prepare-all|prepare-full|smoke|dev|suite|full_23hop|full|mock_demo) ;;
      *) usage >&2; exit 2 ;;
    esac
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

remote="${VLM_REPO_REMOTE:-https://github.com/21cimu/VLM-Reasoning.git}"
branch="${VLM_REPO_BRANCH:-hsgg-evpv}"
export VLM_ROOT_DIR="${VLM_ROOT_DIR:-/home/ubuntu/vLM-reasoning}"
checkout="${VLM_REPO_DIR:-$VLM_ROOT_DIR/repo}"
mkdir -p "$(dirname -- "$checkout")"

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

if [[ "$exp" == multihopspatial ]]; then
  exec bash "$checkout/experiments/multihopspatial/run.sh" "$mode"
fi

if [[ -n "$extra" ]]; then
  exec bash "$checkout/experiments/hsgg_evpv/run.sh" "$mode" "$extra"
fi
exec bash "$checkout/experiments/hsgg_evpv/run.sh" "$mode"
