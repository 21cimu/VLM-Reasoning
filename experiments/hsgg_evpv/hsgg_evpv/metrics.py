"""MultihopSpatial official metrics, hop x view breakdown, Repair/Regression & extension hooks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from .local_evpv import verify_claim_with_evidence
from .schemas import PipelineConfig, PipelineTrace, RelationEvidence, VisualDependencyClaim


def _compute_group_metrics(
    rows: Sequence[PipelineTrace],
    stage: str,
) -> dict[str, Any]:
    """Match official MultihopSpatial denominators & rounding for initial or final stage."""
    total = len(rows)
    if stage == "initial":
        preds = [r.initial.answer_letter for r in rows]
        corrects = [r.initial_mcq_correct for r in rows]
        ious = [r.initial_iou for r in rows]
    else:
        preds = [r.final_answer_letter for r in rows]
        corrects = [r.final_mcq_correct for r in rows]
        ious = [r.final_iou for r in rows]

    evaluated_idx = [i for i, p in enumerate(preds) if p is not None and corrects[i] is not None]
    evaluated = len(evaluated_idx)
    mcq_correct = sum(1 for i in evaluated_idx if corrects[i])
    correct_ious = [
        float(ious[i]) for i in evaluated_idx if corrects[i] and ious[i] is not None
    ]
    grounded_50 = sum(1 for v in correct_ious if v >= 0.5)

    return {
        "total": total,
        "mcq_evaluated": evaluated,
        "mcq_correct": mcq_correct,
        "mcq_accuracy": round(mcq_correct / evaluated * 100.0, 2) if evaluated else 0.0,
        "acc_at_iou50": round(grounded_50 / evaluated * 100.0, 2) if evaluated else 0.0,
        "avg_iou": round(sum(correct_ious) / len(correct_ious), 4) if correct_ious else 0.0,
    }


def _passes_joint(mcq_correct: bool | None, iou: float | None) -> bool:
    return bool(mcq_correct and iou is not None and iou >= 0.5)


def summarize_traces(traces: Sequence[PipelineTrace]) -> dict[str, Any]:
    """Compute overall, 2hop+3hop, hop x view stratified metrics, and Repair/Regression."""
    initial_overall = _compute_group_metrics(traces, "initial")
    final_overall = _compute_group_metrics(traces, "final")

    # Stratified by hop x view
    strata: dict[str, list[PipelineTrace]] = defaultdict(list)
    multihop_23: list[PipelineTrace] = []
    for t in traces:
        strata[f"{t.hop}_{t.view}"].append(t)
        if t.hop in {"2hop", "3hop"}:
            multihop_23.append(t)

    by_stratum = {
        key: {
            "initial": _compute_group_metrics(group, "initial"),
            "final": _compute_group_metrics(group, "final"),
        }
        for key, group in sorted(strata.items())
    }

    # Repair vs Regression accounting
    intervened = sum(1 for t in traces if t.intervened)
    mcq_repairs = sum(1 for t in traces if t.initial_mcq_correct is False and t.final_mcq_correct is True)
    mcq_regressions = sum(1 for t in traces if t.initial_mcq_correct is True and t.final_mcq_correct is False)
    joint_repairs = sum(
        1
        for t in traces
        if not _passes_joint(t.initial_mcq_correct, t.initial_iou)
        and _passes_joint(t.final_mcq_correct, t.final_iou)
    )
    joint_regressions = sum(
        1
        for t in traces
        if _passes_joint(t.initial_mcq_correct, t.initial_iou)
        and not _passes_joint(t.final_mcq_correct, t.final_iou)
    )

    total = len(traces)
    summary: dict[str, Any] = {
        "overall": {
            "initial": initial_overall,
            "final": final_overall,
            "delta_mcq_accuracy": round(final_overall["mcq_accuracy"] - initial_overall["mcq_accuracy"], 2),
            "delta_acc_at_iou50": round(final_overall["acc_at_iou50"] - initial_overall["acc_at_iou50"], 2),
            "delta_avg_iou": round(final_overall["avg_iou"] - initial_overall["avg_iou"], 4),
        },
        "multihop_2_3": {
            "initial": _compute_group_metrics(multihop_23, "initial"),
            "final": _compute_group_metrics(multihop_23, "final"),
        },
        "by_stratum": by_stratum,
        "correction_diagnostics": {
            "total": total,
            "intervened": intervened,
            "intervention_rate": round(intervened / total * 100.0, 2) if total else 0.0,
            "mcq_repairs": mcq_repairs,
            "mcq_regressions": mcq_regressions,
            "mcq_net_gain": mcq_repairs - mcq_regressions,
            "joint_repairs": joint_repairs,
            "joint_regressions": joint_regressions,
            "joint_net_gain": joint_repairs - joint_regressions,
            "avg_vlm_calls": round(sum(t.vlm_calls for t in traces) / total, 2) if total else 0.0,
            "avg_elapsed_sec": round(sum(t.elapsed_sec for t in traces) / total, 3) if total else 0.0,
        },
    }
    return summary


def trace_to_official_prediction_row(trace: PipelineTrace) -> dict[str, Any]:
    """Format a PipelineTrace to match MultihopSpatial official predictions.json row schema."""
    return {
        "id": trace.question_id,
        "image_path": trace.image_path,
        "view": trace.view,
        "hop": trace.hop,
        "question": trace.question,
        "answer": trace.gt_answer,
        "bbox": trace.gt_bbox_xywh,
        "prediction": trace.final_answer_text,
        "pred_bbox": trace.final_bbox_norm,
        "iou": trace.final_iou,
        "score": trace.final_mcq_correct,
        "initial_prediction": trace.initial.answer_text,
        "initial_pred_bbox": trace.initial.pred_bbox_norm,
        "initial_iou": trace.initial_iou,
        "initial_score": trace.initial_mcq_correct,
        "intervened": trace.intervened,
        "revision_aborted_by_reobs": trace.revision_aborted_by_reobs,
        "conflict_claim_ids": trace.conflict_claim_ids,
        "global_evpv_reliability": trace.global_evpv_reliability,
        "vlm_calls": trace.vlm_calls,
    }


def export_scenealign_subgraphs(traces: Sequence[PipelineTrace]) -> list[dict[str, Any]]:
    """SceneAlign hook: export per-step aligned local scene subgraphs for future integration."""
    return [
        {
            "question_id": t.question_id,
            "hop": t.hop,
            "view": t.view,
            "step_subgraph_map": t.step_subgraph_map,
            "verifications": [
                {
                    "claim_id": v.claim_id,
                    "step_index": v.step_index,
                    "reliability_p": v.reliability_p,
                    "status": v.status,
                }
                for v in t.verifications
            ],
        }
        for t in traces
    ]


def evaluate_relprm_sensitivity(
    claim: VisualDependencyClaim,
    clean_evidence: RelationEvidence,
    perturbed_evidence: RelationEvidence,
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    """RelPRM hook: measure local reliability delta under relational evidence perturbation."""
    clean_ver = verify_claim_with_evidence(claim, clean_evidence, config=config)
    pert_ver = verify_claim_with_evidence(claim, perturbed_evidence, config=config)
    return {
        "claim_id": claim.claim_id,
        "predicate": claim.predicate,
        "clean_p": clean_ver.reliability_p,
        "clean_status": clean_ver.status,
        "perturbed_p": pert_ver.reliability_p,
        "perturbed_status": pert_ver.status,
        "delta_p": round(pert_ver.reliability_p - clean_ver.reliability_p, 4),
        "flipped_to_conflict": (clean_ver.status == "SUPPORTED" and pert_ver.status == "CONFLICT"),
    }
