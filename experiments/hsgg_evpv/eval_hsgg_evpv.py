"""CLI, resumable multi-GPU runner & ablation suite orchestrator for HSGG + EVPV."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time
from typing import Any, Sequence

from PIL import Image

from hsgg_evpv.backends import DepthAnythingBackend, MockDepthBackend, MockVLMBackend, QwenVLBackend
from hsgg_evpv.metrics import (
    export_scenealign_subgraphs,
    summarize_traces,
    trace_to_official_prediction_row,
)
from hsgg_evpv.pipeline import HSGGEVPVPipeline, make_ablation_config
from hsgg_evpv.schemas import PipelineTrace, SpatialQuestion


DEFAULT_SUITE_ABLATIONS = (
    "baseline_only",
    "no_crd",
    "no_garf",
    "no_reobserve",
    "global_evpv",
    "full",
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def available_cuda_devices(requested_gpus: int | None = None) -> list[str]:
    """Match experiments/multihopspatial/parallel_eval.py GPU selection semantics."""
    import torch

    visible = torch.cuda.device_count()
    if visible == 0:
        raise SystemExit("CUDA sees 0 devices. Use prepare to stage assets, then attach a GPU.")
    if requested_gpus is None:
        env_val = os.environ.get("VLM_GPU_COUNT")
        if env_val:
            try:
                requested = int(env_val)
            except ValueError:
                raise SystemExit("VLM_GPU_COUNT must be a positive integer.") from None
        else:
            requested = min(4, visible)
    else:
        requested = requested_gpus

    if not 1 <= requested <= visible:
        raise SystemExit(
            f"Requested {requested} GPUs, but CUDA sees {visible}. Set VLM_GPU_COUNT or --gpus to an available count."
        )
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [d.strip() for d in mask.split(",") if d.strip()] if mask else [str(i) for i in range(visible)]
    return devices[:requested]


def select_questions(
    rows: list[dict[str, Any]],
    hops: set[str] | None,
    views: set[str] | None,
    limit: int | None,
    stratified: bool,
    seed: int,
) -> list[dict[str, Any]]:
    filtered = [
        r
        for r in rows
        if (not hops or str(r.get("hop", "")).lower() in hops)
        and (not views or str(r.get("view", "")).lower() in views)
    ]
    if limit is None or limit >= len(filtered):
        return filtered
    if not stratified:
        return filtered[:limit]

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        buckets[(str(row.get("hop", "")).lower(), str(row.get("view", "")).lower())].append(row)
    for key in sorted(buckets.keys()):
        rng.shuffle(buckets[key])

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < limit and any(buckets[k] for k in keys):
        k = keys[idx % len(keys)]
        if buckets[k]:
            selected.append(buckets[k].pop())
        idx += 1
    return selected


def load_questions_for_run(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load questions either from a frozen manifest JSON or from multihop_test_4500.json."""
    if args.manifest:
        payload = json.loads(Path(args.manifest).read_bytes())
        rows = payload["questions"] if isinstance(payload, dict) and "questions" in payload else payload
        if not isinstance(rows, list) or not rows:
            raise SystemExit(f"Manifest {args.manifest} contains no questions.")
        return rows

    data_dir = Path(args.data_dir).resolve()
    label_path = data_dir / "data/multihop_test_4500.json"
    rows = json.loads(label_path.read_bytes())
    hops = {h.strip().lower() for h in args.hops.split(",") if h.strip()} if args.hops else None
    views = {v.strip().lower() for v in args.views.split(",") if v.strip()} if args.views else None
    selected = select_questions(
        rows=rows,
        hops=hops,
        views=views,
        limit=args.limit,
        stratified=args.stratified,
        seed=args.seed,
    )
    if not selected:
        raise SystemExit("No questions matched the requested filter.")
    return selected


def load_completed_shard_records(
    traces_path: Path,
    preds_jsonl_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Read already-completed shard records for crash-safe --resume."""
    completed_traces: dict[str, dict[str, Any]] = {}
    completed_preds: dict[str, dict[str, Any]] = {}
    if traces_path.is_file():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue  # ignore truncated trailing line after hard crash
            if "question_id" in obj:
                completed_traces[str(obj["question_id"])] = obj
    if preds_jsonl_path.is_file():
        for line in preds_jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in obj:
                completed_preds[str(obj["id"])] = obj
    # Keep only IDs present in both files so trace & prediction stay 1:1 aligned.
    valid_ids = set(completed_traces.keys()) & set(completed_preds.keys())
    return (
        {k: completed_traces[k] for k in valid_ids},
        {k: completed_preds[k] for k in valid_ids},
    )


def summarize_merged_predictions(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute official MultihopSpatial overall + hop x view + Repair/Regression metrics."""
    def _calc(subset: Sequence[dict[str, Any]], pred_key: str, score_key: str, iou_key: str) -> dict[str, Any]:
        ev = [r for r in subset if r.get(pred_key) is not None and r.get(score_key) is not None]
        correct = [r for r in ev if r.get(score_key)]
        ious = [float(r[iou_key]) for r in correct if r.get(iou_key) is not None]
        g50 = sum(1 for v in ious if v >= 0.5)
        n = len(ev)
        return {
            "total": len(subset),
            "mcq_evaluated": n,
            "mcq_correct": len(correct),
            "mcq_accuracy": round(len(correct) / n * 100.0, 2) if n else 0.0,
            "acc_at_iou50": round(g50 / n * 100.0, 2) if n else 0.0,
            "avg_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
        }

    init_all = _calc(rows, "initial_prediction", "initial_score", "initial_iou")
    final_all = _calc(rows, "prediction", "score", "iou")
    multihop_23 = [r for r in rows if str(r.get("hop", "")).lower() in {"2hop", "3hop"}]

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        strata[f"{str(r.get('hop', '')).lower()}_{str(r.get('view', '')).lower()}"].append(r)

    intervened = sum(1 for r in rows if r.get("intervened"))
    mcq_rep = sum(1 for r in rows if r.get("initial_score") is False and r.get("score") is True)
    mcq_reg = sum(1 for r in rows if r.get("initial_score") is True and r.get("score") is False)
    joint_rep = sum(
        1
        for r in rows
        if not (r.get("initial_score") and (r.get("initial_iou") or 0.0) >= 0.5)
        and (r.get("score") and (r.get("iou") or 0.0) >= 0.5)
    )
    joint_reg = sum(
        1
        for r in rows
        if (r.get("initial_score") and (r.get("initial_iou") or 0.0) >= 0.5)
        and not (r.get("score") and (r.get("iou") or 0.0) >= 0.5)
    )
    unparsed_ans = sum(1 for r in rows if r.get("prediction") is None)
    unparsed_box = sum(1 for r in rows if r.get("pred_bbox") is None)
    total = len(rows)
    avg_calls = round(sum(float(r.get("vlm_calls", 0)) for r in rows) / total, 2) if total else 0.0

    return {
        "overall": {
            "initial": init_all,
            "final": final_all,
            "delta_mcq_accuracy": round(final_all["mcq_accuracy"] - init_all["mcq_accuracy"], 2),
            "delta_acc_at_iou50": round(final_all["acc_at_iou50"] - init_all["acc_at_iou50"], 2),
            "delta_avg_iou": round(final_all["avg_iou"] - init_all["avg_iou"], 4),
        },
        "multihop_2_3": {
            "initial": _calc(multihop_23, "initial_prediction", "initial_score", "initial_iou"),
            "final": _calc(multihop_23, "prediction", "score", "iou"),
        },
        "by_stratum": {
            k: {
                "initial": _calc(g, "initial_prediction", "initial_score", "initial_iou"),
                "final": _calc(g, "prediction", "score", "iou"),
            }
            for k, g in sorted(strata.items())
        },
        "correction_diagnostics": {
            "total": total,
            "intervened": intervened,
            "intervention_rate": round(intervened / total * 100.0, 2) if total else 0.0,
            "mcq_repairs": mcq_rep,
            "mcq_regressions": mcq_reg,
            "mcq_net_gain": mcq_rep - mcq_reg,
            "joint_repairs": joint_rep,
            "joint_regressions": joint_reg,
            "joint_net_gain": joint_rep - joint_reg,
            "unparsed_answers": unparsed_ans,
            "unparsed_boxes": unparsed_box,
            "avg_vlm_calls": avg_calls,
        },
    }


def summarize_suite_results(
    suite_dir: Path,
    ablations: Sequence[str],
) -> tuple[dict[str, Any], str]:
    """Aggregate metrics across all completed ablations into JSON + Markdown table."""
    table_rows: list[dict[str, Any]] = []
    by_ablation: dict[str, Any] = {}

    for abl in ablations:
        mpath = suite_dir / abl / "metrics.json"
        if not mpath.is_file():
            continue
        metrics = json.loads(mpath.read_bytes())
        by_ablation[abl] = metrics
        fin = metrics["overall"]["final"]
        diag = metrics["correction_diagnostics"]
        strata = metrics.get("by_stratum", {})

        def _s_acc50(key: str) -> str:
            if key not in strata:
                return "-"
            return f"{strata[key]['final']['acc_at_iou50']:.2f}"

        table_rows.append(
            {
                "ablation": abl,
                "n": fin["mcq_evaluated"],
                "mcq_acc": fin["mcq_accuracy"],
                "acc_at_50": fin["acc_at_iou50"],
                "avg_iou": fin["avg_iou"],
                "delta_acc50": metrics["overall"]["delta_acc_at_iou50"],
                "2hop_ego": _s_acc50("2hop_ego"),
                "2hop_exo": _s_acc50("2hop_exo"),
                "3hop_ego": _s_acc50("3hop_ego"),
                "3hop_exo": _s_acc50("3hop_exo"),
                "intervened_pct": diag["intervention_rate"],
                "joint_repairs": diag["joint_repairs"],
                "joint_regressions": diag["joint_regressions"],
                "net_gain": diag["joint_net_gain"],
                "avg_vlm_calls": diag["avg_vlm_calls"],
            }
        )

    lines = [
        "# HSGG + EVPV Ablation Suite Summary",
        "",
        "| Ablation | N | MCQ Acc (%) | Acc@50IoU (%) | Avg IoU | ΔAcc@50 vs Init | 2H-Ego | 2H-Exo | 3H-Ego | 3H-Exo | Interv. (%) | Repairs | Regress. | Net | VLM Calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table_rows:
        lines.append(
            f"| `{r['ablation']}` | {r['n']} | {r['mcq_acc']:.2f} | {r['acc_at_50']:.2f} | "
            f"{r['avg_iou']:.4f} | {r['delta_acc50']:+.2f} | {r['2hop_ego']} | {r['2hop_exo']} | "
            f"{r['3hop_ego']} | {r['3hop_exo']} | {r['intervened_pct']:.1f} | "
            f"{r['joint_repairs']} | {r['joint_regressions']} | {r['net_gain']:+d} | {r['avg_vlm_calls']:.2f} |"
        )
    md = "\n".join(lines) + "\n"
    payload = {"ablations": list(ablations), "rows": table_rows, "details": by_ablation}
    write_json(suite_dir / "suite_summary.json", payload)
    (suite_dir / "suite_summary.md").write_text(md, encoding="utf-8")
    return payload, md


def pack_all_results(all_dir: Path) -> tuple[Path, Path]:
    """Generate combined ALL_SUMMARY.md and a clean lightweight .tar.gz handback archive."""
    all_dir = all_dir.resolve()
    sections: list[str] = [
        f"# HSGG + EVPV Full Run Summary (`{all_dir.name}`)",
        "",
    ]

    smoke_metrics = all_dir / "01_smoke_qwen3_4b" / "metrics.json"
    if smoke_metrics.is_file():
        sm = json.loads(smoke_metrics.read_bytes())
        fin = sm["overall"]["final"]
        diag = sm["correction_diagnostics"]
        sections.extend(
            [
                "## 1. Smoke Gate (`01_smoke_qwen3_4b`)",
                "",
                f"- Evaluated: {fin['mcq_evaluated']} | MCQ Acc: {fin['mcq_accuracy']:.2f}% | "
                f"Acc@50IoU: {fin['acc_at_iou50']:.2f}% | Avg IoU: {fin['avg_iou']:.4f} | "
                f"Unparsed answers/boxes: {diag['unparsed_answers']}/{diag['unparsed_boxes']}",
                "",
            ]
        )

    for title, subdir in (
        ("## 2. Main 6-Ablation Suite (`02_suite_qwen3_4b`)", "02_suite_qwen3_4b"),
        ("## 3. Strong-Backbone Comparison (`03_suite_mhs_4b`)", "03_suite_mhs_4b"),
    ):
        md_file = all_dir / subdir / "suite_summary.md"
        if md_file.is_file():
            body = md_file.read_text(encoding="utf-8").strip()
            # Drop leading H1 line from child suite_summary.md to keep clean heading hierarchy.
            lines = body.splitlines()
            if lines and lines[0].startswith("# "):
                body = "\n".join(lines[1:]).strip()
            sections.extend([title, "", body, ""])

    summary_path = all_dir / "ALL_SUMMARY.md"
    summary_path.write_text("\n".join(sections).strip() + "\n", encoding="utf-8")

    archive_path = all_dir.parent / f"{all_dir.name}.tar.gz"
    keep_names = {
        "ALL_SUMMARY.md",
        "master_console.log",
        "versions.tsv",
        "console.log",
        "config.json",
        "suite_summary.md",
        "suite_summary.json",
        "metrics.json",
        "predictions.json",
        "traces.jsonl",
        "scenealign_subgraphs.json",
    }
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in sorted(all_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(all_dir)
            if any(part.startswith("shard-") for part in rel.parts):
                continue
            if path.name not in keep_names:
                continue
            tar.add(path, arcname=str(Path(all_dir.name) / rel))

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"Combined summary written to: {summary_path}", flush=True)
    print(f"Handback archive ready: {archive_path} ({size_mb:.2f} MB)", flush=True)
    return summary_path, archive_path


def run_mock_demo(output_dir: Path, ablation: str) -> None:
    """Offline self-contained demonstration verifying the full 5-stage pipeline without GPU."""
    img = Image.new("RGB", (640, 480), color=(240, 240, 240))
    row = {
        "id": 9001,
        "image_path": "mock_demo.jpg",
        "image_resolution": "640x480",
        "view": "exo",
        "hop": "2hop",
        "question": (
            "Which object on the left side of the image is farthest from the refrigerator? "
            "<choice>(a) floor lamp, (b) table, (c) electric kettle, (d) gas stove</choice> "
            "And provide the bounding box coordinate of the region related to your answer."
        ),
        "question_tag": (
            "Which object <POS>on the left side of</POS> the image is <REL>farthest</REL> "
            "from the refrigerator? <choice>(a) floor lamp, (b) table, (c) electric kettle, (d) gas stove</choice>"
        ),
        "answer": "(c) electric kettle",
        "bbox": [32.0, 220.0, 96.0, 100.0],
    }

    def mock_generate(_image: Image.Image | None, prompt: str) -> str:
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "entities": [
                        {"label": "refrigerator", "instances": [{"bbox": [760, 120, 950, 880], "confidence": 0.95}]},
                        {"label": "floor lamp", "instances": [{"bbox": [360, 200, 440, 750], "confidence": 0.90}]},
                        {"label": "table", "instances": [{"bbox": [520, 460, 720, 820], "confidence": 0.90}]},
                        {"label": "electric kettle", "instances": [{"bbox": [50, 458, 200, 667], "confidence": 0.93}]},
                        {"label": "gas stove", "instances": [{"bbox": [580, 500, 740, 860], "confidence": 0.91}]},
                    ]
                }
            )
        if "INDEPENDENT, neutral local visual check" in prompt:
            return json.dumps(
                {
                    "verified_fact": "The electric kettle [C3] on the far left is clearly farthest from the refrigerator.",
                    "verified_predicate": "farthest_from",
                    "verified_target_label": "electric kettle",
                    "verified_target_tag": "C3",
                    "confidence": 0.95,
                }
            )
        if "Locate the EXACT object" in prompt:
            return "Bounding Box: [50, 458, 200, 667]"
        if "Revise ONLY the conflicting reasoning step" in prompt:
            return json.dumps(
                {
                    "revised_reasoning": "Comparing left-side objects, the electric kettle at [50, 458, 200, 667] is farthest from the refrigerator.",
                    "answer": "(c) electric kettle",
                    "bounding_box": [50, 458, 200, 667],
                }
            )
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "exo",
                    "ego_anchor": None,
                    "reasoning_steps": [
                        {
                            "step_text": "The floor lamp is on the left side of the image.",
                            "visual_dependency": {
                                "type": "position",
                                "subject": "floor lamp",
                                "predicate": "on_left_side",
                                "object": None,
                                "view": "exo",
                                "ref_anchor": None,
                            },
                        },
                        {
                            "step_text": "The floor lamp is the farthest object from the refrigerator.",
                            "visual_dependency": {
                                "type": "relation",
                                "subject": "floor lamp",
                                "predicate": "farthest_from",
                                "object": "refrigerator",
                                "view": "exo",
                                "ref_anchor": None,
                            },
                        },
                    ],
                }
            )
        return (
            "The floor lamp is on the left side of the image and looks far from the refrigerator.\n"
            "Answer: (a) floor lamp\n"
            "Bounding Box: [360, 200, 440, 750]"
        )

    def mock_logits(image: Image.Image | None, prompt: str, letters: Sequence[str]) -> dict[str, float]:
        if "on the left side of the image" in prompt:
            return {"A": 2.5 if image else 0.3, "B": -1.0, "C": -1.5}
        if image is not None:
            return {ltr: (2.2 if ltr == "C" else -0.8) for ltr in letters}
        return {ltr: (1.8 if ltr == "B" else 0.0) for ltr in letters}

    depth = MockDepthBackend(
        default_depth=0.5,
        box_depths=[
            ([0.76, 0.12, 0.95, 0.88], 0.30),
            ([0.36, 0.20, 0.44, 0.75], 0.40),
            ([0.05, 0.458, 0.20, 0.667], 0.85),
        ],
    )
    cfg = make_ablation_config(ablation)
    pipe = HSGGEVPVPipeline(vlm=MockVLMBackend(mock_generate, mock_logits), depth_backend=depth, config=cfg)
    trace = pipe.run_one(SpatialQuestion.from_row(row), img)
    summary = summarize_traces([trace])

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "metrics.json", summary)
    write_json(output_dir / "predictions.json", [trace_to_official_prediction_row(trace)])
    write_json(output_dir / "scenealign_subgraphs.json", export_scenealign_subgraphs([trace]))
    (output_dir / "traces.jsonl").write_text(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_worker(args: argparse.Namespace) -> None:
    shard_dir = Path(args.worker_dir).resolve()
    questions_rows = json.loads((shard_dir / "questions.json").read_bytes())
    image_root = Path(args.image_root).resolve()

    traces_path = shard_dir / "traces.jsonl"
    preds_jsonl_path = shard_dir / "predictions.jsonl"

    completed_traces: dict[str, dict[str, Any]] = {}
    completed_preds: dict[str, dict[str, Any]] = {}
    if args.resume:
        completed_traces, completed_preds = load_completed_shard_records(traces_path, preds_jsonl_path)
        if completed_preds:
            print(f"[{shard_dir.name}] Resuming: {len(completed_preds)}/{len(questions_rows)} already completed.", flush=True)

    pending_rows = [row for row in questions_rows if str(row["id"]) not in completed_preds]

    if pending_rows:
        vlm = QwenVLBackend(
            model_path=args.model_path,
            use_flash_attention=args.flash_attention,
        )
        depth = None if args.no_depth else DepthAnythingBackend(model_id=args.depth_model)
        cfg = make_ablation_config(
            args.ablation,
            garf_tau=args.garf_tau,
            crd_alpha=args.crd_alpha,
            crd_beta=args.crd_beta,
        )
        pipeline = HSGGEVPVPipeline(vlm=vlm, depth_backend=depth, config=cfg)

        # Rewrite valid completed records cleanly before appending so any truncated crash tail cannot fuse.
        with (
            traces_path.open("w", encoding="utf-8") as trace_stream,
            preds_jsonl_path.open("w", encoding="utf-8") as pred_stream,
        ):
            for qid, t_obj in completed_traces.items():
                trace_stream.write(json.dumps(t_obj, ensure_ascii=False) + "\n")
                pred_stream.write(json.dumps(completed_preds[qid], ensure_ascii=False) + "\n")
            trace_stream.flush()
            pred_stream.flush()

            done_count = len(completed_preds)
            for row in pending_rows:
                q = SpatialQuestion.from_row(row)
                img_path = image_root / q.image_path
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                trace = pipeline.run_one(q, rgb)
                t_dict = trace.to_dict()
                p_row = trace_to_official_prediction_row(trace)
                trace_stream.write(json.dumps(t_dict, ensure_ascii=False) + "\n")
                trace_stream.flush()
                pred_stream.write(json.dumps(p_row, ensure_ascii=False) + "\n")
                pred_stream.flush()
                completed_traces[str(q.id)] = t_dict
                completed_preds[str(q.id)] = p_row
                done_count += 1
                if done_count % 10 == 0 or done_count == len(questions_rows):
                    print(f"[{shard_dir.name}] {done_count}/{len(questions_rows)} done", flush=True)

    ordered_preds = [completed_preds[str(row["id"])] for row in questions_rows]
    ordered_traces = [completed_traces[str(row["id"])] for row in questions_rows]
    # Rewrite clean deduplicated traces.jsonl in canonical shard order at shard completion.
    with traces_path.open("w", encoding="utf-8") as clean_trace_stream:
        for obj in ordered_traces:
            clean_trace_stream.write(json.dumps(obj, ensure_ascii=False) + "\n")

    write_json(shard_dir / "predictions.json", ordered_preds)
    write_json(shard_dir / "metrics.json", summarize_merged_predictions(ordered_preds))


def run_single_ablation_sharded(
    args: argparse.Namespace,
    selected: list[dict[str, Any]],
    ablation: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Run one ablation across visible CUDA devices with optional --resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final_metrics_path = out_dir / "metrics.json"
    final_preds_path = out_dir / "predictions.json"
    if args.resume and final_metrics_path.is_file() and final_preds_path.is_file():
        existing_preds = json.loads(final_preds_path.read_bytes())
        if len(existing_preds) == len(selected) and [str(r["id"]) for r in existing_preds] == [str(r["id"]) for r in selected]:
            print(f"[{ablation}] Already complete ({len(selected)} rows) in {out_dir}; skipping.", flush=True)
            return json.loads(final_metrics_path.read_bytes())

    data_dir = Path(args.data_dir).resolve()
    image_root = data_dir / "data/images"
    devices = available_cuda_devices(args.gpus)
    devices = devices[: min(len(devices), len(selected))]

    run_cfg = dict(vars(args))
    run_cfg["ablation"] = ablation
    run_cfg["devices"] = devices
    run_cfg["question_count"] = len(selected)
    write_json(out_dir / "config.json", run_cfg)

    stagger_sec = float(os.environ.get("VLM_SHARD_STAGGER_SEC", "0") or "0")
    jobs: list[tuple[Path, subprocess.Popen[Any]]] = []
    shard_dirs: list[Path] = []
    try:
        for rank, dev in enumerate(devices):
            if rank > 0 and stagger_sec > 0:
                print(f"[{ablation}] Staggering GPU {dev} launch by {stagger_sec:.0f}s...", flush=True)
                time.sleep(stagger_sec)
            start = rank * len(selected) // len(devices)
            end = (rank + 1) * len(selected) // len(devices)
            shard = selected[start:end]
            sdir = out_dir / f"shard-{rank:02d}"
            sdir.mkdir(parents=True, exist_ok=True)
            write_json(sdir / "questions.json", shard)
            shard_dirs.append(sdir)
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--worker-dir",
                str(sdir),
                "--image-root",
                str(image_root),
                "--model-path",
                args.model_path,
                "--depth-model",
                args.depth_model,
                "--ablation",
                ablation,
                "--garf-tau",
                str(args.garf_tau),
                "--crd-alpha",
                str(args.crd_alpha),
                "--crd-beta",
                str(args.crd_beta),
            ]
            if args.no_depth:
                cmd.append("--no-depth")
            if args.flash_attention:
                cmd.append("--flash-attention")
            if args.resume:
                cmd.append("--resume")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=dev)
            with (sdir / "console.log").open("a" if args.resume else "w", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            jobs.append((sdir, proc))
            print(f"[{ablation}] GPU {dev}: {len(shard)} questions -> {sdir / 'console.log'}", flush=True)

        pending = dict(jobs)
        while pending:
            for sdir, proc in list(pending.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                if rc != 0:
                    raise SystemExit(
                        f"[{ablation}] Worker {sdir.name} failed with code {rc}. See {sdir / 'console.log'}."
                    )
                del pending[sdir]
            if pending:
                time.sleep(1.0)
    finally:
        for _, proc in jobs:
            if proc.poll() is None:
                proc.terminate()
        for _, proc in jobs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    all_preds: list[dict[str, Any]] = []
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as merged_traces:
        for sdir in shard_dirs:
            rows = json.loads((sdir / "predictions.json").read_bytes())
            all_preds.extend(rows)
            merged_traces.write((sdir / "traces.jsonl").read_text(encoding="utf-8"))

    if [str(r["id"]) for r in all_preds] != [str(r["id"]) for r in selected]:
        raise SystemExit(f"[{ablation}] Merged prediction IDs do not match input order.")

    write_json(final_preds_path, all_preds)
    merged_summary = summarize_merged_predictions(all_preds)
    merged_summary["devices"] = devices
    merged_summary["ablation"] = ablation
    write_json(final_metrics_path, merged_summary)

    fin = merged_summary["overall"]["final"]
    diag = merged_summary["correction_diagnostics"]
    print(
        f"[{ablation}] MCQ={fin['mcq_accuracy']:.2f}% | Acc@50IoU={fin['acc_at_iou50']:.2f}% "
        f"(Δ{merged_summary['overall']['delta_acc_at_iou50']:+.2f}) | AvgIoU={fin['avg_iou']:.4f} | "
        f"Interv={diag['intervention_rate']:.1f}% | Repairs={diag['joint_repairs']} Regress={diag['joint_regressions']}",
        flush=True,
    )
    if not fin["mcq_evaluated"] or diag["unparsed_boxes"] == len(all_preds):
        raise SystemExit(f"[{ablation}] Produced no parsed answers or no parsed boxes.")
    return merged_summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Training-free HSGG + EVPV evaluation on MultihopSpatial.")
    p.add_argument("--check-devices", action="store_true", help="Verify CUDA device availability and exit.")
    p.add_argument("--pack-all-dir", default="", help="Aggregate ALL_SUMMARY.md and .tar.gz for a completed 'all' run directory.")
    p.add_argument(
        "--mode",
        choices=("mock_demo", "smoke", "dev", "suite", "full_23hop", "full"),
        default="dev",
    )
    p.add_argument("--data-dir", default="benchmark", help="Directory containing data/multihop_test_4500.json and data/images/")
    p.add_argument("--manifest", default="", help="Optional frozen manifest JSON generated by prepare_assets.py")
    p.add_argument("--model-path", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Small-hf")
    p.add_argument("--no-depth", action="store_true")
    p.add_argument("--flash-attention", action="store_true")
    p.add_argument(
        "--ablation",
        choices=("full", "baseline_only", "no_crd", "no_garf", "no_reobserve", "no_reground", "global_evpv", "single_shot_s1"),
        default="full",
    )
    p.add_argument(
        "--suite-ablations",
        default=",".join(DEFAULT_SUITE_ABLATIONS),
        help="Comma-separated ablation list used when --mode suite.",
    )
    p.add_argument("--hops", default="", help="Comma-separated hops (e.g. '2hop,3hop').")
    p.add_argument("--views", default="", help="Comma-separated views (e.g. 'ego,exo').")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--stratified", action="store_true")
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="Resume cleanly from existing shard traces.jsonl / suite folders.")
    p.add_argument("--output-dir", default="")
    p.add_argument("--garf-tau", type=float, default=0.3)
    p.add_argument("--crd-alpha", type=float, default=1.0)
    p.add_argument("--crd-beta", type=float, default=0.1)
    # Internal worker arguments
    p.add_argument("--worker-dir", default="")
    p.add_argument("--image-root", default="")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.check_devices:
        print("Selected CUDA devices:", ", ".join(available_cuda_devices(args.gpus)), flush=True)
        return

    if args.pack_all_dir:
        pack_all_results(Path(args.pack_all_dir))
        return

    if args.worker_dir:
        run_worker(args)
        return

    if args.mode == "mock_demo":
        out = Path(args.output_dir or "results/mock_demo").resolve()
        run_mock_demo(out, args.ablation)
        return

    if args.mode == "smoke":
        args.hops = args.hops or "2hop,3hop"
        args.limit = args.limit or 5
        args.stratified = True
    elif args.mode in {"dev", "suite"}:
        args.hops = args.hops or "2hop,3hop"
        args.limit = args.limit or 200
        args.stratified = True
    elif args.mode == "full_23hop":
        args.hops = args.hops or "2hop,3hop"

    selected = load_questions_for_run(args)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    if args.mode == "suite":
        ablations = [a.strip() for a in args.suite_ablations.split(",") if a.strip()]
        suite_dir = (
            Path(args.output_dir).resolve()
            if args.output_dir
            else Path(f"results/suite-{stamp}").resolve()
        )
        suite_dir.mkdir(parents=True, exist_ok=True)
        for abl in ablations:
            run_single_ablation_sharded(args, selected, abl, suite_dir / abl)
        _, md = summarize_suite_results(suite_dir, ablations)
        print("\n" + md, flush=True)
        return

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else Path(f"results/{args.mode}-{args.ablation}-{stamp}").resolve()
    )
    run_single_ablation_sharded(args, selected, args.ablation, out_dir)


if __name__ == "__main__":
    main()
