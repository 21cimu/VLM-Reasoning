"""Stage and verify pinned MultihopSpatial data, frozen VLM, and depth model assets.

Supports GPU-less preparation, automatic reuse of existing server directories
(runs/multihopspatial or /home/ubuntu/projects/vlm/VLM-reasoning/models), and
deterministic frozen manifest generation for reproducible multi-ablation suites.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any


DATA_REPO_ID = "etri-vilab/MultihopSpatial"
DATA_REVISION = "6c962f5227acc133d2196cbf89f09441c7ccb703"
LABEL_REL_PATH = "data/multihop_test_4500.json"
LABEL_SHA256 = "26e20426052b49d97f8122c31deb1399d349a7e679e92632e951afd78dc8e32a"

DEPTH_REPO_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_LOCAL_SUBDIR = "depth-anything-v2-small"

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3-4b": {
        "repo_id": "Qwen/Qwen3-VL-4B-Instruct",
        "revision": None,
        "local_subdir": "qwen3-vl-4b-instruct",
        "reuse_candidates": (
            "/home/ubuntu/projects/vlm/VLM-reasoning/models/Qwen3-VL-4B-Instruct",
            "/media/ubuntu/data/models/Qwen3-VL-4B-Instruct",
        ),
        "sha256": {},
    },
    "mhs-4b": {
        "repo_id": "etri-vilab/MultiHopSpatial-Qwen3-VL-4B-Instruct",
        "revision": "c7148d4d58d4708032b5386ade8bb1b8ac6219a5",
        "local_subdir": "model-4b",
        "reuse_candidates": (),
        "sha256": {
            "model-00001-of-00002.safetensors": "40e5edfd6d1900e3becbee63ba73b7ac467f0bc883a5e92951b5e15931b368e1",
            "model-00002-of-00002.safetensors": "118a08f6258024c195d741d46df053248187ca6f32a96a8da2d0414f95b27008",
        },
    },
    "qwen2.5-7b": {
        "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": None,
        "local_subdir": "qwen2.5-vl-7b-instruct",
        "reuse_candidates": (
            "/home/ubuntu/projects/vlm/VLM-reasoning/models/Qwen2.5-VL-7B-Instruct",
            "/media/ubuntu/data/models/Qwen2.5-VL-7B-Instruct",
        ),
        "sha256": {},
    },
}

DEFAULT_DEV_SEED = 20261227


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_frozen_manifest(
    rows: list[dict[str, Any]],
    mode: str,
    seed: int = DEFAULT_DEV_SEED,
    dev_limit: int = 200,
    smoke_limit: int = 5,
) -> list[dict[str, Any]]:
    """Deterministically build the exact question subset for each execution mode."""
    if mode in {"full", "prepare-full"}:
        return list(rows)
    if mode == "full_23hop":
        return [r for r in rows if str(r.get("hop", "")).lower() in {"2hop", "3hop"}]

    # Stratified balanced selection across 2hop/3hop x ego/exo
    target_limit = smoke_limit if mode == "smoke" else dev_limit
    pool = [r for r in rows if str(r.get("hop", "")).lower() in {"2hop", "3hop"}]
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in pool:
        key = (str(row.get("hop", "")).lower(), str(row.get("view", "")).lower())
        buckets[key].append(row)

    rng = random.Random(seed)
    for key in sorted(buckets.keys()):
        rng.shuffle(buckets[key])

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < target_limit and any(buckets[k] for k in keys):
        k = keys[idx % len(keys)]
        if buckets[k]:
            selected.append(buckets[k].pop())
        idx += 1
    return selected


def _is_valid_hf_model_dir(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        index = json.loads(index_file.read_bytes())
        weight_files = sorted(set(index.get("weight_map", {}).values()))
        return bool(weight_files) and all((path / f).is_file() for f in weight_files)
    return (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()


def resolve_or_download_vlm(
    model_preset: str,
    model_path_override: str,
    models_root: Path,
    base_multihop_run: Path,
    offline_only: bool = False,
) -> Path:
    """Resolve an existing local VLM directory or download the pinned HF snapshot."""
    if model_path_override:
        cand = Path(model_path_override)
        if cand.is_dir() and _is_valid_hf_model_dir(cand):
            return cand.resolve()
        # Allow shorthand 'model-4b' pointing into base_multihop_run/model-4b
        if model_path_override == "model-4b" and _is_valid_hf_model_dir(base_multihop_run / "model-4b"):
            return (base_multihop_run / "model-4b").resolve()
        if not cand.exists() and "/" in model_path_override:
            # Custom HuggingFace repo_id -> download into models_root
            target = models_root / model_path_override.replace("/", "__")
            if _is_valid_hf_model_dir(target):
                return target.resolve()
            if offline_only:
                raise SystemExit(f"Offline mode enabled, but custom model {target} is not downloaded.")
            from huggingface_hub import snapshot_download

            target.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                model_path_override,
                local_dir=str(target),
                ignore_patterns=["*.md", "result.png", "*.png"],
                max_workers=4,
            )
            return target.resolve()
        raise SystemExit(f"MODEL_PATH='{model_path_override}' does not point to a complete local HF model.")

    if model_preset not in MODEL_PRESETS:
        raise SystemExit(f"Unknown MODEL_PRESET='{model_preset}'. Choose from: {sorted(MODEL_PRESETS)}")

    spec = MODEL_PRESETS[model_preset]
    candidates: list[Path] = [models_root / spec["local_subdir"]]
    if model_preset == "mhs-4b":
        candidates.insert(0, base_multihop_run / "model-4b")
    for extra in spec["reuse_candidates"]:
        candidates.append(Path(extra))

    for cand in candidates:
        if _is_valid_hf_model_dir(cand):
            _verify_model_sha256(cand, spec["sha256"])
            return cand.resolve()

    if offline_only:
        raise SystemExit(
            f"Offline mode enabled, but VLM preset '{model_preset}' was not found in: "
            + ", ".join(str(c) for c in candidates)
        )

    from huggingface_hub import snapshot_download

    target = models_root / spec["local_subdir"]
    target.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "local_dir": str(target),
        "ignore_patterns": ["result.png", "*.png"],
        "max_workers": 4,
    }
    if spec["revision"]:
        kwargs["revision"] = spec["revision"]
    snapshot_download(spec["repo_id"], **kwargs)
    if not _is_valid_hf_model_dir(target):
        raise SystemExit(f"Downloaded VLM directory {target} is incomplete.")
    _verify_model_sha256(target, spec["sha256"])
    return target.resolve()


def _verify_model_sha256(model_dir: Path, expected: dict[str, str]) -> None:
    for rel, digest in expected.items():
        fpath = model_dir / rel
        if not fpath.is_file():
            raise SystemExit(f"Missing expected weight file: {fpath}")
        actual = sha256_file(fpath)
        if actual != digest:
            raise SystemExit(f"SHA-256 mismatch for {fpath}: expected {digest}, got {actual}")


def resolve_or_download_depth(
    depth_model_override: str,
    models_root: Path,
    offline_only: bool = False,
) -> Path:
    """Resolve local Depth Anything V2 weights or download them for offline execution."""
    if depth_model_override and Path(depth_model_override).is_dir():
        cand = Path(depth_model_override)
        if _is_valid_hf_model_dir(cand):
            return cand.resolve()

    repo_id = depth_model_override or DEPTH_REPO_ID
    local_name = DEPTH_LOCAL_SUBDIR if repo_id == DEPTH_REPO_ID else repo_id.replace("/", "__")
    target = models_root / local_name
    if _is_valid_hf_model_dir(target):
        return target.resolve()
    if offline_only:
        raise SystemExit(f"Offline mode enabled, but depth model not found at {target}.")

    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id, local_dir=str(target), max_workers=4)
    if not _is_valid_hf_model_dir(target):
        raise SystemExit(f"Downloaded depth model directory {target} is incomplete.")
    return target.resolve()


def resolve_or_download_dataset(
    data_dir: Path,
    base_multihop_run: Path,
    mode: str,
    manifest_out: Path,
    seed: int = DEFAULT_DEV_SEED,
    dev_limit: int = 200,
    smoke_limit: int = 5,
    offline_only: bool = False,
) -> tuple[Path, Path, int]:
    """Ensure MultihopSpatial JSON + required images exist, verify SHA-256, and save manifest."""
    # Prefer reusing base_multihop_run/benchmark if data_dir doesn't already have the JSON.
    effective_data_dir = data_dir
    if not (effective_data_dir / LABEL_REL_PATH).is_file():
        shared_bench = base_multihop_run / "benchmark"
        if (shared_bench / LABEL_REL_PATH).is_file():
            effective_data_dir = shared_bench

    labels_path = effective_data_dir / LABEL_REL_PATH
    if not labels_path.is_file():
        if offline_only:
            raise SystemExit(f"Offline mode enabled, but {labels_path} is missing.")
        from huggingface_hub import hf_hub_download

        effective_data_dir.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            DATA_REPO_ID,
            LABEL_REL_PATH,
            repo_type="dataset",
            revision=DATA_REVISION,
            local_dir=str(effective_data_dir),
        )

    actual_sha = sha256_file(labels_path)
    if actual_sha != LABEL_SHA256:
        raise SystemExit(
            f"SHA-256 mismatch for {labels_path}: expected {LABEL_SHA256}, got {actual_sha}"
        )

    rows = json.loads(labels_path.read_bytes())
    if len(rows) != 4500:
        raise SystemExit(f"Expected 4,500 official questions in {labels_path}, found {len(rows)}.")

    # For 'prepare' (default fast prep), stage the exact 200-question dev/suite set.
    manifest_mode = "dev" if mode == "prepare" else mode
    selected = build_frozen_manifest(
        rows=rows,
        mode=manifest_mode,
        seed=seed,
        dev_limit=dev_limit,
        smoke_limit=smoke_limit,
    )
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(
        json.dumps(
            {
                "dataset": DATA_REPO_ID,
                "data_revision": DATA_REVISION,
                "label_sha256": LABEL_SHA256,
                "mode": manifest_mode,
                "seed": seed,
                "count": len(selected),
                "questions": selected,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lstrip_chars = "/\\"
    required_images = sorted(
        {f"data/images/{r['image_path'].lstrip(lstrip_chars)}" for r in selected}
    )
    missing_images = [rel for rel in required_images if not (effective_data_dir / rel).is_file()]
    if missing_images:
        if offline_only:
            raise SystemExit(
                f"Offline mode enabled, but {len(missing_images)} images are missing under {effective_data_dir} "
                f"(first: {missing_images[0]})."
            )
        from huggingface_hub import snapshot_download

        print(
            f"Downloading {len(missing_images)} missing dataset images into {effective_data_dir}...",
            flush=True,
        )
        # Avoid O(N_repo * N_patterns) fnmatch stalls when pulling hundreds/thousands of images.
        patterns = ["data/images/*"] if len(missing_images) > 500 else missing_images
        snapshot_download(
            DATA_REPO_ID,
            repo_type="dataset",
            revision=DATA_REVISION,
            local_dir=str(effective_data_dir),
            allow_patterns=patterns,
            max_workers=4,
        )
        still_missing = [rel for rel in required_images if not (effective_data_dir / rel).is_file()]
        if still_missing:
            raise SystemExit(
                f"Missing {len(still_missing)} required images after download; first: {still_missing[0]}"
            )

    return effective_data_dir.resolve(), manifest_out.resolve(), len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage & verify assets for HSGG + EVPV experiments.")
    parser.add_argument(
        "--mode",
        choices=("prepare", "prepare-full", "smoke", "dev", "suite", "full_23hop", "full"),
        required=True,
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base-multihop-run", type=Path, required=True)
    parser.add_argument("--model-preset", default="qwen3-4b")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--depth-model", default="")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    parser.add_argument("--dev-limit", type=int, default=200)
    parser.add_argument("--smoke-limit", type=int, default=5)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--resolved-env-out", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    base_run = args.base_multihop_run.resolve()
    models_root = run_dir / "models"
    data_dir = Path(args.data_dir).resolve() if args.data_dir else (run_dir / "benchmark")

    manifest_tag = "dev" if args.mode in {"prepare", "dev", "suite"} else args.mode
    if manifest_tag == "dev" and args.dev_limit != 200:
        manifest_out = run_dir / "manifests" / f"manifest_dev_n{args.dev_limit}_seed{args.seed}.json"
    else:
        manifest_out = run_dir / "manifests" / f"manifest_{manifest_tag}_seed{args.seed}.json"

    resolved_data_dir, resolved_manifest, count = resolve_or_download_dataset(
        data_dir=data_dir,
        base_multihop_run=base_run,
        mode=args.mode,
        manifest_out=manifest_out,
        seed=args.seed,
        dev_limit=args.dev_limit,
        smoke_limit=args.smoke_limit,
        offline_only=args.offline_only,
    )
    resolved_model = resolve_or_download_vlm(
        model_preset=args.model_preset,
        model_path_override=args.model_path,
        models_root=models_root,
        base_multihop_run=base_run,
        offline_only=args.offline_only,
    )
    resolved_depth = ""
    if not args.no_depth:
        resolved_depth = str(
            resolve_or_download_depth(
                depth_model_override=args.depth_model,
                models_root=models_root,
                offline_only=args.offline_only,
            )
        )

    payload = {
        "RESOLVED_DATA_DIR": str(resolved_data_dir),
        "RESOLVED_MANIFEST": str(resolved_manifest),
        "RESOLVED_MODEL_PATH": str(resolved_model),
        "RESOLVED_DEPTH_PATH": resolved_depth,
        "EXPECTED_ROWS": count,
        "DATA_REVISION": DATA_REVISION,
        "MODEL_PRESET": args.model_preset,
    }
    args.resolved_env_out.parent.mkdir(parents=True, exist_ok=True)
    args.resolved_env_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Assets verified: {count} questions ({resolved_manifest.name}), "
        f"model={resolved_model}, depth={resolved_depth or 'DISABLED'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
