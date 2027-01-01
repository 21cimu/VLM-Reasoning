"""Stage 3: Local EVPV per-relation verification, conflict attribution & global ablation."""

from __future__ import annotations

import math
from typing import Sequence

from .checklist import canonicalize_predicate, get_antonym, is_camera_viewer, is_geometric_predicate
from .geometry import compute_iou, evaluate_spatial_geometry
from .schemas import (
    ClaimVerification,
    EntityNode,
    PipelineConfig,
    RelationEvidence,
    VisualDependencyClaim,
)


def _check_multi_instance_conflict(
    claim: VisualDependencyClaim,
    evidence: RelationEvidence,
    initial_pred_bbox_norm: list[float] | None = None,
    image_size: tuple[int, int] = (1000, 1000),
) -> tuple[bool, EntityNode | None, str]:
    """Check if another localized instance of the same label satisfies the spatial claim better."""
    if len(evidence.subject_nodes) <= 1:
        return False, None, ""

    obj_node = evidence.object_nodes[0] if evidence.object_nodes else evidence.anchor_node
    ego_heading = evidence.geometry.ego_heading if evidence.geometry else None

    scored: list[tuple[float, EntityNode]] = []
    for node in evidence.subject_nodes:
        g = evaluate_spatial_geometry(
            predicate=claim.predicate,
            subj_box=node.bbox_norm,
            obj_box=obj_node.bbox_norm if obj_node is not None else None,
            subj_z=node.depth_median,
            obj_z=obj_node.depth_median if obj_node is not None else None,
            view=claim.view,
            ego_heading=ego_heading,
            image_size=image_size,
        )
        score = g.geom_score if g.geom_score is not None else 0.5
        scored.append((score, node))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_node = scored[0]

    # Identify which instance matches the initial predicted box (if provided).
    chosen_node = evidence.subject_nodes[0]
    if initial_pred_bbox_norm is not None:
        chosen_node = max(
            evidence.subject_nodes,
            key=lambda n: compute_iou(n.bbox_norm, initial_pred_bbox_norm),
        )
    chosen_score = next((s for s, n in scored if n.node_id == chosen_node.node_id), 0.5)

    # Conflict if an alternative instance strongly satisfies the spatial claim while chosen does not.
    if best_node.node_id != chosen_node.node_id and best_score >= 0.70 and chosen_score <= 0.45:
        return (
            True,
            best_node,
            f"multi-instance ambiguity for '{claim.subject}': instance {best_node.node_id} satisfies {claim.predicate} "
            f"(score={best_score:.2f}) whereas initial instance {chosen_node.node_id} fails (score={chosen_score:.2f})",
        )
    return False, None, ""


def compute_evpv_gate(reliability: float, tau: float = 0.5, beta: float = 10.0) -> float:
    """EVPV Eq. (9) smooth reliability gating factor: alpha(r) = sigmoid(beta * (r - tau))."""
    x = max(-40.0, min(40.0, beta * (reliability - tau)))
    return round(1.0 / (1.0 + math.exp(-x)), 5)


def verify_claim_with_evidence(
    claim: VisualDependencyClaim,
    evidence: RelationEvidence,
    config: PipelineConfig | None = None,
    initial_pred_bbox_norm: list[float] | None = None,
    image_size: tuple[int, int] = (1000, 1000),
) -> ClaimVerification:
    """Compute independent local reliability p_j, gate alpha(p_j), and conflict status.

    Pure function by design so RelPRM perturbation & evidence sensitivity tests can invoke
    it directly on perturbed claims or perturbed RelationEvidence objects.
    """
    cfg = config or PipelineConfig()
    pred = canonicalize_predicate(claim.predicate)
    antonym = get_antonym(pred)

    # EVPV Appendix B.1 safeguard: unclassifiable vague predicates get neutral p_j = 0.5.
    if pred == "related_to" and evidence.geometry is None and evidence.gg_crd is None and evidence.attribute_support is None:
        return ClaimVerification(
            claim_id=claim.claim_id,
            step_index=claim.step_index,
            predicate=pred,
            p_entity=0.5,
            p_geom=None,
            p_crd=None,
            reliability_p=0.5,
            local_gate_alpha=compute_evpv_gate(0.5, tau=cfg.evpv_gate_tau, beta=cfg.evpv_gate_beta),
            status="UNCERTAIN",
            evidence_summary="Unclassifiable claim assigned neutral support p=0.50 (EVPV Appendix B.1)",
        )

    # Camera-self subjects ("I", "the viewer") refer to the camera frame, not a detectable scene object.
    if is_camera_viewer(claim.subject):
        return ClaimVerification(
            claim_id=claim.claim_id,
            step_index=claim.step_index,
            predicate=pred,
            p_entity=0.85,
            p_geom=None,
            p_crd=None,
            reliability_p=0.85,
            local_gate_alpha=compute_evpv_gate(0.85, tau=cfg.evpv_gate_tau, beta=cfg.evpv_gate_beta),
            status="SUPPORTED",
            evidence_summary="Camera-self viewpoint subject uses camera forward frame directly",
        )

    # 1. Entity grounding reliability p_entity
    camera_ref = is_camera_viewer(claim.obj) or (claim.obj is None and is_camera_viewer(claim.ref_anchor))
    needs_object = (
        claim.claim_type != "attribute"
        and not camera_ref
        and pred not in {"on_left_side", "on_right_side", "on_top_side", "on_bottom_side", "highest", "lowest", "facing"}
    )
    multi_conflict = False
    alt_node: EntityNode | None = None
    multi_reason = ""

    if not evidence.subject_nodes:
        p_entity = 0.15
    elif needs_object and not evidence.object_nodes and evidence.anchor_node is None:
        p_entity = 0.35
    else:
        multi_conflict, alt_node, multi_reason = _check_multi_instance_conflict(
            claim, evidence, initial_pred_bbox_norm=initial_pred_bbox_norm, image_size=image_size
        )
        if multi_conflict:
            p_entity = 0.25
        else:
            primary_conf = max(n.confidence for n in evidence.subject_nodes)
            p_entity = min(1.0, max(0.2, primary_conf))

    # 2. Geometric & superlative reliability p_geom
    p_geom: float | None = None
    geom_contradicted = False
    geom_strongly_supported = False
    if evidence.geometry is not None and evidence.geometry.geom_score is not None:
        p_geom = float(evidence.geometry.geom_score)
        geom_contradicted = evidence.geometry.geom_verdict == "CONTRADICTED"
        geom_strongly_supported = (
            evidence.geometry.geom_verdict == "SUPPORTED" and p_geom >= cfg.geom_protect_threshold
        )

    # 3. Contrastive decoding (GG-CRD) or attribute verification score p_crd
    p_crd: float | None = None
    crd_antonym_veto = False
    crd_hallucination_veto = False
    suggested_predicate: str | None = None
    suggested_entity: str | None = None
    geom_protected = is_geometric_predicate(pred) and geom_strongly_supported

    if claim.claim_type == "attribute" and evidence.attribute_support is not None:
        p_crd = float(evidence.attribute_support)
    elif evidence.gg_crd is not None:
        p_crd = float(evidence.gg_crd.claimed_prob)
        if evidence.gg_crd.best_predicate != pred and evidence.gg_crd.best_prob >= 0.50:
            suggested_predicate = evidence.gg_crd.best_predicate
        # Geometry Protection: verified 2D/3D/Ego geometry on pure geometric predicates cannot be
        # overturned by GG-CRD alone (prevents subtracting true geometry from flipping correct answers).
        if not geom_protected:
            if (
                antonym is not None
                and evidence.gg_crd.antonym_prob >= cfg.antonym_veto_threshold
                and evidence.gg_crd.best_predicate == antonym
            ):
                crd_antonym_veto = True
                suggested_predicate = antonym
            elif (
                not is_geometric_predicate(pred)
                and evidence.gg_crd.hallucination_gap >= 0.30
                and evidence.gg_crd.claimed_prob < 0.35
            ):
                crd_hallucination_veto = True
                suggested_predicate = evidence.gg_crd.best_predicate

    # Superlative winner suggestion if geometry contradicted the claimed subject.
    if evidence.superlative_ranking and geom_contradicted:
        top_cand = evidence.superlative_ranking[0]["label"]
        if top_cand.lower() != claim.subject.lower():
            suggested_entity = top_cand
    if multi_conflict and alt_node is not None:
        suggested_entity = f"{alt_node.label} ({alt_node.node_id})"

    # 4. Weighted local fusion + local catastrophic-conflict cap
    if is_geometric_predicate(pred) and p_geom is not None:
        w_ent, w_geom, w_crd = 0.25, 0.55, 0.20
    else:
        w_ent, w_geom, w_crd = 0.25, 0.35, 0.40
    weighted_terms: list[tuple[float, float]] = [(w_ent, p_entity)]
    if p_geom is not None:
        weighted_terms.append((w_geom, p_geom))
    if p_crd is not None:
        weighted_terms.append((w_crd, p_crd))
    total_w = sum(w for w, _ in weighted_terms)
    reliability_p = sum(w * s for w, s in weighted_terms) / max(total_w, 1e-9)

    conflict_type: str | None = None
    summary_parts: list[str] = []

    if multi_conflict:
        reliability_p = min(reliability_p, 0.28)
        conflict_type = "multi_instance_ambiguity"
        summary_parts.append(multi_reason)

    if geom_contradicted and p_geom is not None:
        reliability_p = min(reliability_p, min(0.32, p_geom + 0.08))
        if conflict_type is None:
            if claim.view == "ego" and pred in {"left_of", "right_of", "in_front_of", "behind"}:
                conflict_type = "ego_perspective_conflict"
            elif evidence.superlative_ranking:
                conflict_type = "superlative_conflict"
            else:
                conflict_type = "geometry_conflict"
        if evidence.geometry and evidence.geometry.geom_reason:
            summary_parts.append(f"Geometry: {evidence.geometry.geom_reason}")

    if crd_antonym_veto or crd_hallucination_veto:
        reliability_p = min(reliability_p, min(0.30, p_crd if p_crd is not None else 0.30))
        if conflict_type is None:
            conflict_type = "relation_contradiction"
        assert evidence.gg_crd is not None
        summary_parts.append(
            f"GG-CRD favors '{evidence.gg_crd.best_predicate}' (p={evidence.gg_crd.best_prob:.2f}) "
            f"over claimed '{pred}' (p={evidence.gg_crd.claimed_prob:.2f}, amateur={evidence.gg_crd.amateur_claimed_prob:.2f})"
        )

    if claim.claim_type == "attribute" and p_crd is not None and p_crd <= 0.35:
        reliability_p = min(reliability_p, p_crd)
        if conflict_type is None:
            conflict_type = "attribute_mismatch"
        summary_parts.append(f"Attribute check contradicts '{claim.obj}' on '{claim.subject}' (p={p_crd:.2f})")

    if not evidence.subject_nodes:
        reliability_p = min(reliability_p, 0.35)
        if conflict_type is None:
            conflict_type = "entity_ungrounded"
        summary_parts.append(f"Subject '{claim.subject}' could not be localized in image")

    reliability_p = round(max(0.0, min(1.0, reliability_p)), 4)

    # 5. Three-state decision: SUPPORTED / CONFLICT / UNCERTAIN
    if conflict_type is not None or reliability_p < cfg.conflict_threshold:
        status = "CONFLICT"
        if conflict_type is None:
            conflict_type = "low_reliability"
    elif reliability_p >= cfg.support_threshold:
        status = "SUPPORTED"
    else:
        status = "UNCERTAIN"

    if not summary_parts:
        geom_txt = f"geom={p_geom:.2f}" if p_geom is not None else "geom=n/a"
        crd_txt = f"crd={p_crd:.2f}" if p_crd is not None else "crd=n/a"
        summary_parts.append(f"Local verification {status} (entity={p_entity:.2f}, {geom_txt}, {crd_txt})")

    return ClaimVerification(
        claim_id=claim.claim_id,
        step_index=claim.step_index,
        predicate=pred,
        p_entity=round(p_entity, 4),
        p_geom=round(p_geom, 4) if p_geom is not None else None,
        p_crd=round(p_crd, 4) if p_crd is not None else None,
        reliability_p=reliability_p,
        local_gate_alpha=compute_evpv_gate(reliability_p, tau=cfg.evpv_gate_tau, beta=cfg.evpv_gate_beta),
        status=status,
        conflict_type=conflict_type,
        suggested_predicate=suggested_predicate,
        suggested_entity=suggested_entity,
        evidence_summary="; ".join(summary_parts),
    )


def compute_global_evpv_reliability(
    verifications: Sequence[ClaimVerification],
    eps: float = 1e-6,
) -> float:
    """Original EVPV Eq. (5) smoothed geometric mean across all claims (for ablation)."""
    if not verifications:
        return 1.0
    avg_log = sum(math.log(eps + max(0.0, v.reliability_p)) for v in verifications) / len(verifications)
    return round(math.exp(avg_log), 5)


def verify_all_claims(
    claims: Sequence[VisualDependencyClaim],
    evidences: Sequence[RelationEvidence],
    config: PipelineConfig | None = None,
    initial_pred_bbox_norm: list[float] | None = None,
    image_size: tuple[int, int] = (1000, 1000),
) -> tuple[list[ClaimVerification], float]:
    """Verify every visual dependency claim independently and return (verifications, global_r)."""
    ev_by_id = {ev.claim_id: ev for ev in evidences}
    verifications: list[ClaimVerification] = []
    for claim in claims:
        ev = ev_by_id.get(claim.claim_id, RelationEvidence(claim_id=claim.claim_id))
        verifications.append(
            verify_claim_with_evidence(
                claim=claim,
                evidence=ev,
                config=config,
                initial_pred_bbox_norm=initial_pred_bbox_norm,
                image_size=image_size,
            )
        )
    global_r = compute_global_evpv_reliability(verifications)
    return verifications, global_r
