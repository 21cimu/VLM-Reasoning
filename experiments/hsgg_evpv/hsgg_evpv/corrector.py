"""Stages 4 & 5: Conflict-gated local ROI+SoM re-observation and targeted reasoning revision."""

from __future__ import annotations

from typing import Any, Sequence

from PIL import Image

from .checklist import (
    canonicalize_predicate,
    extract_json_object,
    parse_answer_from_text,
    parse_bbox_from_text,
)
from .geometry import compute_iou, norm_xyxy_to_qwen1000, qwen1000_to_norm_xyxy, union_box
from .hsgg_evidence import VLMBackend, draw_labeled_boxes_on_crop
from .schemas import (
    ClaimVerification,
    EntityNode,
    InitialReasoningOutput,
    PipelineConfig,
    RelationEvidence,
    ReobservationResult,
    SpatialQuestion,
    VisualDependencyClaim,
)


SOM_PALETTE: list[tuple[int, int, int]] = [
    (220, 38, 38),   # red
    (37, 99, 235),   # blue
    (22, 163, 74),   # green
    (234, 88, 12),   # orange
    (147, 51, 234),  # purple
    (8, 145, 178),   # cyan
]


def select_claims_for_reobservation(
    verifications: Sequence[ClaimVerification],
    global_reliability: float,
    config: PipelineConfig,
) -> list[ClaimVerification]:
    """Conflict Gate: decide which claims (if any) require active local re-observation."""
    if config.verification_mode == "global":
        if global_reliability >= config.conflict_threshold:
            return []
        ranked = sorted(verifications, key=lambda v: v.reliability_p)
        return ranked[: config.max_reobserve_claims]

    # Local verification mode: trigger only on explicit CONFLICT (plus optional UNCERTAIN).
    flagged = [v for v in verifications if v.status == "CONFLICT"]
    if not flagged and config.uncertain_triggers_reobserve:
        flagged = [v for v in verifications if v.status == "UNCERTAIN"]
    flagged.sort(key=lambda v: v.reliability_p)
    return flagged[: config.max_reobserve_claims]


def _collect_som_boxes(
    claim: VisualDependencyClaim,
    evidence: RelationEvidence,
) -> tuple[list[tuple[str, list[float], tuple[int, int, int]]], list[dict[str, Any]]]:
    """Assemble deduplicated Set-of-Mark colored boxes and legend for local re-observation."""
    labeled_boxes: list[tuple[str, list[float], tuple[int, int, int]]] = []
    legend: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(tag: str, role: str, node: EntityNode) -> None:
        if node.node_id in seen_ids:
            return
        seen_ids.add(node.node_id)
        color = SOM_PALETTE[len(labeled_boxes) % len(SOM_PALETTE)]
        labeled_boxes.append((f"[{tag}]", node.bbox_norm, color))
        legend.append(
            {
                "tag": tag,
                "role": role,
                "node_id": node.node_id,
                "label": node.label,
                "bbox_norm": node.bbox_norm,
                "bbox_1000": norm_xyxy_to_qwen1000(node.bbox_norm),
                "depth_median": node.depth_median,
                "attributes": node.attributes,
            }
        )

    for idx, node in enumerate(evidence.subject_nodes, start=1):
        _add(f"S{idx}", "subject", node)
    for idx, node in enumerate(evidence.object_nodes, start=1):
        _add(f"R{idx}", "reference", node)
    if evidence.anchor_node is not None:
        _add("ANCHOR", "ego_anchor", evidence.anchor_node)

    # For superlative / candidate comparison conflicts, include all localized option candidates.
    if claim.predicate in {"closest_to", "farthest_from", "closer_to", "farther_from", "highest", "lowest"}:
        cand_idx = 0
        for cand_lbl, nodes in evidence.candidate_nodes.items():
            for node in nodes[:1]:
                cand_idx += 1
                _add(f"C{cand_idx}", f"candidate:{cand_lbl}", node)

    return labeled_boxes, legend


def reobserve_conflict(
    vlm: VLMBackend,
    image: Image.Image,
    question: SpatialQuestion,
    claim: VisualDependencyClaim,
    evidence: RelationEvidence,
    verification: ClaimVerification,
    config: PipelineConfig,
) -> ReobservationResult:
    """Stage 4: Hypothesis-neutral (context-blind) local ROI + SoM re-observation.

    Deliberately withholds the initial answer and upstream conflict diagnosis so the frozen
    VLM serves as an independent visual witness rather than echoing a potentially noisy alert.
    """
    labeled_boxes, legend = _collect_som_boxes(claim, evidence)
    roi = union_box([b for _, b, _ in labeled_boxes], pad=config.roi_padding) if labeled_boxes else [0.0, 0.0, 1.0, 1.0]
    som_img = draw_labeled_boxes_on_crop(image, roi, labeled_boxes) if labeled_boxes else image

    legend_lines = "\n".join(
        f"- [{item['tag']}] ({item['role']}): '{item['label']}', bbox={item['bbox_1000']}, relative_depth={item['depth_median']}"
        for item in legend
    ) or "- (no pre-localized boxes; inspect the cropped view directly)"

    ego_note = (
        "Evaluate from the [ANCHOR] person's EGO-CENTRIC perspective: first determine which direction "
        "[ANCHOR] is facing (if facing toward the camera, their LEFT is image RIGHT)."
        if claim.view == "ego"
        else "Evaluate from the camera/image viewpoint."
    )

    if claim.predicate in {"closest_to", "farthest_from", "closer_to", "farther_from", "highest", "lowest"}:
        neutral_task = (
            f"Compare the marked boxes in this cropped image and objectively determine which marked box "
            f"best satisfies the relation '{claim.predicate.replace('_', ' ')}' relative to '{claim.obj or 'the image'}'."
        )
    elif verification.conflict_type == "multi_instance_ambiguity":
        neutral_task = (
            f"Multiple instances of '{claim.subject}' are marked. Objectively determine which marked box "
            f"satisfies the spatial constraint in the question."
        )
    else:
        neutral_task = (
            f"Look closely at '{claim.subject}' and '{claim.obj or 'the image'}' in this cropped view "
            f"and objectively state their true spatial relation."
        )

    prompt = (
        "You are performing an INDEPENDENT, neutral local visual check on a cropped region.\n"
        f"Question context: {question.stem}\n"
        f"Task: {neutral_task}\n"
        f"{ego_note}\n\n"
        f"Marked Regions in the Cropped Image:\n{legend_lines}\n\n"
        "Judge strictly from the visible image (do not guess), and respond with a single valid JSON object:\n"
        "{\n"
        '  "verified_fact": "Clear one-sentence factual observation from the cropped image",\n'
        '  "verified_predicate": "observed spatial predicate (e.g., left_of, right_of, in_front_of, behind, closest_to, farthest_from, on_left_side, on_right_side)",\n'
        '  "verified_target_label": "exact label of the entity/option supported by the cropped image, or null",\n'
        '  "verified_target_tag": "box tag from the legend above (e.g., S1, S2, C1) or null",\n'
        '  "ego_heading": "toward_camera | away_from_camera | facing_left | facing_right | null",\n'
        '  "confidence": 0.9\n'
        "}\n"
    )
    raw = vlm.generate(som_img, prompt, max_new_tokens=256)
    payload = extract_json_object(raw) or {}

    verified_fact = str(payload.get("verified_fact") or raw.strip()[:240]).strip()
    raw_pred = payload.get("verified_predicate")
    verified_pred = canonicalize_predicate(str(raw_pred)) if raw_pred not in (None, "", "null") else None
    raw_target_lbl = payload.get("verified_target_label")
    verified_target_lbl = str(raw_target_lbl).strip() if raw_target_lbl not in (None, "", "null") else None

    raw_tag = payload.get("verified_target_tag")
    verified_bbox: list[float] | None = None
    if raw_tag not in (None, "", "null"):
        tag_clean = str(raw_tag).strip().strip("[]").upper()
        for item in legend:
            if item["tag"].upper() == tag_clean:
                verified_bbox = list(item["bbox_norm"])
                if verified_target_lbl is None:
                    verified_target_lbl = item["label"]
                break

    if verified_bbox is None and isinstance(payload.get("verified_bbox"), list) and len(payload["verified_bbox"]) == 4:
        verified_bbox = qwen1000_to_norm_xyxy(payload["verified_bbox"])

    raw_heading = payload.get("ego_heading")
    ego_heading = canonicalize_predicate(str(raw_heading)) if raw_heading not in (None, "", "null") else None
    if ego_heading not in {"toward_camera", "away_from_camera", "facing_left", "facing_right"}:
        ego_heading = None
    try:
        conf = float(payload.get("confidence", 0.75))
    except (TypeError, ValueError):
        conf = 0.75

    return ReobservationResult(
        claim_id=claim.claim_id,
        roi_bbox_norm=roi,
        som_legend=legend,
        verified_fact=verified_fact,
        verified_predicate=verified_pred,
        verified_target_label=verified_target_lbl,
        verified_target_bbox_norm=verified_bbox,
        ego_heading=ego_heading,
        confidence=max(0.0, min(1.0, conf)),
        raw_response=raw,
    )


def reobservations_confirm_initial(
    claims: Sequence[VisualDependencyClaim],
    reobservations: Sequence[ReobservationResult],
    verifications: Sequence[ClaimVerification],
    initial: InitialReasoningOutput,
    question: SpatialQuestion,
) -> bool:
    """Return True if independent Stage-4 re-observation actually CONFIRMS the initial answer/box.

    Prevents false-positive alerts from overwriting an already-correct answer.
    """
    if not reobservations:
        return False
    claim_by_id = {c.claim_id: c for c in claims}
    ver_by_id = {v.claim_id: v for v in verifications}
    init_opt = question.options.get(initial.answer_letter or "", "").strip().lower()

    for ro in reobservations:
        claim = claim_by_id.get(ro.claim_id)
        ver = ver_by_id.get(ro.claim_id)
        if claim is None or ver is None:
            return False
        # Never abort if a hard geometry / ego / multi-instance / superlative conflict wasn't clearly confirmed.
        if ro.confidence < 0.70:
            return False
        if (
            ver.conflict_type == "ego_perspective_conflict"
            and ver.p_geom is not None
            and ver.p_geom <= 0.25
        ):
            # Hard ego-flip geometry contradiction should proceed to revision unless heading itself changed.
            return False
        if ver.conflict_type == "multi_instance_ambiguity":
            if (
                ro.verified_target_bbox_norm is None
                or initial.pred_bbox_norm is None
                or compute_iou(ro.verified_target_bbox_norm, initial.pred_bbox_norm) < 0.5
            ):
                return False
            continue

        pred_agrees = (ro.verified_predicate is not None) and (
            canonicalize_predicate(ro.verified_predicate) == canonicalize_predicate(claim.predicate)
        )
        target_agrees = True
        expected_subj = claim.subject.strip().lower()
        if ro.verified_target_label:
            ro_t = ro.verified_target_label.strip().lower()
            subj_match = bool(expected_subj) and ((ro_t in expected_subj) or (expected_subj in ro_t))
            opt_match = bool(init_opt) and ((ro_t in init_opt) or (init_opt in ro_t))
            target_agrees = subj_match or opt_match
        if not (pred_agrees and target_agrees):
            return False
    return True


def reground_target_object(
    vlm: VLMBackend,
    image: Image.Image,
    question: SpatialQuestion,
    answer_text: str,
    reobservations: Sequence[ReobservationResult],
) -> tuple[list[float] | None, str]:
    """Step 5b: Dedicated single-purpose target bbox re-grounding after answer revision."""
    clean_label = answer_text.split(")", 1)[-1].strip() if ")" in answer_text else answer_text.strip()
    fact_lines = "\n".join(f"- {r.verified_fact}" for r in reobservations if r.verified_fact)
    fact_block = f"\nVerified spatial observations:\n{fact_lines}\n" if fact_lines else ""
    prompt = (
        f"Locate the EXACT object '{clean_label}' in the image that answers this question:\n"
        f"Question: {question.stem}\n"
        f"Selected Answer: {answer_text}\n"
        f"{fact_block}\n"
        "If multiple similar objects exist, ground ONLY the specific instance satisfying the spatial relations.\n"
        "Output ONLY one line with the tight bounding box in [0, 1000] integer coordinates:\n"
        "Bounding Box: [x1, y1, x2, y2]\n"
    )
    raw = vlm.generate(image, prompt, max_new_tokens=96)
    box = parse_bbox_from_text(raw)
    if box is None:
        payload = extract_json_object(raw)
        if payload:
            raw_box = payload.get("bounding_box") or payload.get("bbox")
            if isinstance(raw_box, list) and len(raw_box) == 4:
                try:
                    box = qwen1000_to_norm_xyxy([float(v) for v in raw_box])
                except (TypeError, ValueError):
                    box = None
    return box, raw


def revise_reasoning_and_answer(
    vlm: VLMBackend,
    image: Image.Image,
    question: SpatialQuestion,
    initial: InitialReasoningOutput,
    verifications: Sequence[ClaimVerification],
    reobservations: Sequence[ReobservationResult],
    entities: dict[str, list[EntityNode]],
    config: PipelineConfig,
    evidences: Sequence[RelationEvidence] = (),
) -> tuple[str | None, str | None, list[float] | None, str]:
    """Stage 5: Revise only conflicting steps using verified local evidence and output final answer+bbox."""
    options_str = ", ".join(f"({k}) {v}" for k, v in sorted(question.options.items()))
    init_steps_str = "\n".join(
        f"  Step {s.step_index}: {s.step_text}" for s in initial.steps
    ) or f"  Initial answer: {initial.answer_text}"

    ver_lines = "\n".join(
        f"  - [{v.status}] claim {v.claim_id} (step {v.step_index}, p={v.reliability_p:.2f}): {v.evidence_summary}"
        for v in verifications
    )
    ranking_lines: list[str] = []
    for ev in evidences:
        if ev.superlative_ranking:
            ranked_str = ", ".join(
                f"{idx}. {item['label']} (d={item['metric']:.3f}"
                + (", violates_filter" if item.get("passes_prereq") is False else "")
                + ")"
                for idx, item in enumerate(ev.superlative_ranking, start=1)
            )
            ranking_lines.append(f"  - 3D metric ranking ({ev.claim_id}): {ranked_str}")
    ranking_block = (
        "\nHSGG 3D Metric Rankings:\n" + "\n".join(ranking_lines) + "\n"
        if ranking_lines
        else ""
    )
    reobs_lines = "\n".join(
        f"  - Re-observed {r.claim_id}: {r.verified_fact}"
        + (f" | verified_predicate={r.verified_predicate}" if r.verified_predicate else "")
        + (f" | verified_target={r.verified_target_label}" if r.verified_target_label else "")
        + (
            f" | verified_bbox={norm_xyxy_to_qwen1000(r.verified_target_bbox_norm)}"
            if r.verified_target_bbox_norm is not None
            else ""
        )
        for r in reobservations
    ) or "  - (rely on HSGG geometric, 3D ranking, and contrastive diagnostics above)"

    prompt = (
        "You previously answered a multi-hop spatial question, and local visual verification detected conflicts.\n"
        "Revise ONLY the conflicting reasoning step(s) and their downstream conclusion using the verified local evidence.\n\n"
        f"Question: {question.stem}\n"
        f"Choices: {options_str}\n\n"
        f"Initial Reasoning:\n{init_steps_str}\n"
        f"Initial Answer: {initial.answer_text} | Initial BBox: "
        f"{norm_xyxy_to_qwen1000(initial.pred_bbox_norm) if initial.pred_bbox_norm else None}\n\n"
        f"Local HSGG + EVPV Verification Diagnostics:\n{ver_lines}\n"
        f"{ranking_block}\n"
        f"Targeted Local Re-observation Evidence:\n{reobs_lines}\n\n"
        "Return ONLY a single valid JSON object:\n"
        "{\n"
        '  "revised_reasoning": "Concise corrected reasoning chain reflecting the verified local evidence",\n'
        '  "answer": "(x) option text",\n'
        '  "bounding_box": [x1, y1, x2, y2]\n'
        "}\n"
        "bounding_box must be the final target answer object in [0, 1000] integer coordinates.\n"
    )
    raw = vlm.generate(image, prompt, max_new_tokens=384)
    payload = extract_json_object(raw)

    answer_letter: str | None = None
    answer_text: str | None = None
    final_bbox: list[float] | None = None

    if payload is not None:
        raw_ans = payload.get("answer") or payload.get("final_answer")
        if isinstance(raw_ans, str):
            answer_letter, answer_text = parse_answer_from_text(raw_ans, question.options)
        raw_box = payload.get("bounding_box") or payload.get("bbox")
        if isinstance(raw_box, list) and len(raw_box) == 4:
            try:
                final_bbox = qwen1000_to_norm_xyxy([float(v) for v in raw_box])
            except (TypeError, ValueError):
                final_bbox = None

    if answer_letter is None:
        answer_letter, answer_text = parse_answer_from_text(raw, question.options)
    if final_bbox is None:
        final_bbox = parse_bbox_from_text(raw)

    # Safe fallback to initial prediction if revision output could not be parsed.
    if answer_letter is None:
        answer_letter = initial.answer_letter
        answer_text = initial.answer_text

    # Optional entity-box alignment for verified local target when multi-instance or missing box.
    if config.snap_bbox_to_verified_entity and answer_letter is not None:
        chosen_label = question.options.get(answer_letter, "").strip().lower()
        verified_box_match = next(
            (
                r.verified_target_bbox_norm
                for r in reobservations
                if r.verified_target_bbox_norm is not None
                and r.verified_target_label
                and (
                    chosen_label in r.verified_target_label.lower()
                    or r.verified_target_label.lower() in chosen_label
                )
            ),
            None,
        )
        has_multi_conflict = any(v.conflict_type == "multi_instance_ambiguity" for v in verifications)
        if final_bbox is None and verified_box_match is not None:
            final_bbox = verified_box_match
        elif (
            has_multi_conflict
            and verified_box_match is not None
            and final_bbox is not None
            and compute_iou(final_bbox, verified_box_match) < 0.25
        ):
            final_bbox = verified_box_match
        elif final_bbox is None:
            # Look up localized box for the revised answer option before falling back to initial box.
            matched_nodes = entities.get(chosen_label, [])
            if matched_nodes:
                final_bbox = list(matched_nodes[0].bbox_norm)
            else:
                final_bbox = initial.pred_bbox_norm

    if final_bbox is None:
        final_bbox = initial.pred_bbox_norm

    return answer_letter, answer_text, final_bbox, raw
