"""Unit tests for Stage 1 EVPV checklist parsing, fallback extraction, Local EVPV & RelPRM hook."""

from __future__ import annotations

import json

from hsgg_evpv.checklist import parse_initial_reasoning
from hsgg_evpv.corrector import select_claims_for_reobservation
from hsgg_evpv.local_evpv import (
    compute_evpv_gate,
    compute_global_evpv_reliability,
    verify_all_claims,
    verify_claim_with_evidence,
)
from hsgg_evpv.metrics import evaluate_relprm_sensitivity
from hsgg_evpv.schemas import (
    ClaimVerification,
    ContrastiveRelationScore,
    EntityNode,
    PairGeometryEvidence,
    PipelineConfig,
    RelationEvidence,
    SpatialQuestion,
    VisualDependencyClaim,
)


def _sample_ego_question() -> SpatialQuestion:
    return SpatialQuestion.from_row(
        {
            "id": 101,
            "image_path": "ego_01.jpg",
            "image_resolution": "640x480",
            "view": "ego",
            "hop": "3hop",
            "question": (
                "From the perspective of the person wearing white, who among the sitting people "
                "to his right is closest to him? "
                "<choice>(a) woman holding white bowl, (b) woman in black holding food, "
                "(c) man in black holding food, (d) person with sunglasses on head</choice> "
                "And provide the bounding box coordinate of the region related to your answer."
            ),
            "question_tag": (
                "From the perspective of the person wearing white, who among the <ATT>sitting people</ATT> "
                "<POS>to his right</POS> is <REL>closest</REL> to him?"
            ),
            "answer": "(b) woman in black holding food",
            "bbox": [100.0, 120.0, 120.0, 200.0],
        }
    )


def test_parse_fenced_checklist_json_and_resolve_ego_pronoun() -> None:
    q = _sample_ego_question()
    raw = (
        "Here is my analysis:\n```json\n"
        + json.dumps(
            {
                "reasoning_steps": [
                    {
                        "step_text": "The person wearing white is facing toward the camera.",
                        "visual_dependency": {
                            "type": "perspective",
                            "subject": "person wearing white",
                            "predicate": "facing",
                            "object": "toward_camera",
                            "view": "ego",
                            "ref_anchor": "person wearing white",
                        },
                    },
                    {
                        "step_text": "The man in black holding food is to his right.",
                        "visual_dependency": {
                            "type": "position",
                            "subject": "man in black holding food",
                            "predicate": "to his right",
                            "object": "him",
                            "view": "ego",
                            "ref_anchor": "person wearing white",
                        },
                    },
                    {
                        "step_text": "Therefore choose option (c).",
                        "visual_dependency": None,
                    },
                ],
                "answer": "(c) man in black holding food",
                "bounding_box": [680, 430, 990, 870],
            }
        )
        + "\n```"
    )
    out = parse_initial_reasoning(raw, q)
    assert out.parse_ok is True
    assert out.answer_letter == "c"
    assert len(out.steps) == 3
    assert len(out.claims) == 2
    assert out.claims[1].predicate == "right_of"
    # Pronoun "him" must resolve to explicit ego anchor.
    assert out.claims[1].obj == "person wearing white"
    assert out.pred_bbox_norm == [0.68, 0.43, 0.99, 0.87]


def test_fallback_extractor_runs_when_vlm_omits_checklist() -> None:
    q = _sample_ego_question()
    raw = "Answer: (b) woman in black holding food\nBounding Box: [150, 250, 350, 660]"
    out = parse_initial_reasoning(raw, q)
    assert out.answer_letter == "b"
    assert out.pred_bbox_norm == [0.15, 0.25, 0.35, 0.66]
    preds = {c.predicate for c in out.claims}
    assert "facing" in preds
    assert "right_of" in preds
    assert "closest_to" in preds
    assert "has_attribute" in preds


def test_local_evpv_isolates_conflicting_claim_without_contaminating_valid_claim() -> None:
    c1 = VisualDependencyClaim(
        claim_id="c1",
        step_index=1,
        claim_type="position",
        subject="lamp",
        predicate="on_left_side",
        obj=None,
        view="exo",
    )
    c2 = VisualDependencyClaim(
        claim_id="c2",
        step_index=2,
        claim_type="relation",
        subject="lamp",
        predicate="in_front_of",
        obj="sofa",
        view="exo",
    )

    ev1 = RelationEvidence(
        claim_id="c1",
        subject_nodes=[EntityNode(node_id="e1", label="lamp", bbox_norm=[0.1, 0.2, 0.2, 0.6], confidence=0.95)],
        geometry=PairGeometryEvidence(
            d_2d=0.0, d_depth=0.0, d_raw=0.0, scale_factor=0.0, d_final=0.0,
            tau=0.3, passed_garf=True, dx=-0.35, dy=0.0, geom_score=0.92, geom_verdict="SUPPORTED",
        ),
        gg_crd=ContrastiveRelationScore(
            claimed_predicate="on_left_side",
            candidate_predicates=["on_left_side", "on_right_side", "center"],
            expert_probs={"on_left_side": 0.90, "on_right_side": 0.05, "center": 0.05},
            amateur_probs={"on_left_side": 0.60, "on_right_side": 0.20, "center": 0.20},
            contrastive_probs={"on_left_side": 0.94, "on_right_side": 0.03, "center": 0.03},
            best_predicate="on_left_side",
            claimed_prob=0.94,
            best_prob=0.94,
            amateur_claimed_prob=0.60,
            hallucination_gap=-0.34,
            antonym_prob=0.03,
        ),
    )
    ev2 = RelationEvidence(
        claim_id="c2",
        subject_nodes=[EntityNode(node_id="e1", label="lamp", bbox_norm=[0.1, 0.2, 0.2, 0.6], depth_median=0.80, confidence=0.95)],
        object_nodes=[EntityNode(node_id="e2", label="sofa", bbox_norm=[0.2, 0.4, 0.6, 0.8], depth_median=0.30, confidence=0.95)],
        geometry=PairGeometryEvidence(
            d_2d=0.25, d_depth=0.50, d_raw=0.75, scale_factor=0.45, d_final=0.34,
            tau=0.3, passed_garf=False, dx=-0.25, dy=-0.20, dz=0.50, geom_score=0.10, geom_verdict="CONTRADICTED",
            geom_reason="exo dz=+0.500 (positive means behind)",
        ),
        gg_crd=ContrastiveRelationScore(
            claimed_predicate="in_front_of",
            candidate_predicates=["in_front_of", "behind", "same_depth"],
            expert_probs={"in_front_of": 0.20, "behind": 0.75, "same_depth": 0.05},
            amateur_probs={"in_front_of": 0.65, "behind": 0.25, "same_depth": 0.10},
            contrastive_probs={"in_front_of": 0.08, "behind": 0.90, "same_depth": 0.02},
            best_predicate="behind",
            claimed_prob=0.08,
            best_prob=0.90,
            amateur_claimed_prob=0.65,
            hallucination_gap=0.57,
            antonym_prob=0.90,
        ),
    )

    vers, global_r = verify_all_claims([c1, c2], [ev1, ev2], PipelineConfig())
    assert vers[0].status == "SUPPORTED"
    assert vers[0].reliability_p >= 0.85
    assert vers[1].status == "CONFLICT"
    assert vers[1].suggested_predicate == "behind"
    assert vers[1].reliability_p <= 0.30
    assert global_r == compute_global_evpv_reliability(vers)

    # RelPRM perturbation sensitivity hook: flipping clean evidence -> contradictory evidence must drop p_j sharply.
    clean_ev2 = RelationEvidence(
        claim_id="c2",
        subject_nodes=ev2.subject_nodes,
        object_nodes=ev2.object_nodes,
        geometry=PairGeometryEvidence(
            d_2d=0.20, d_depth=0.20, d_raw=0.40, scale_factor=0.40, d_final=0.16,
            tau=0.3, passed_garf=True, dx=-0.20, dy=0.0, dz=-0.20, geom_score=0.90, geom_verdict="SUPPORTED",
        ),
        gg_crd=ContrastiveRelationScore(
            claimed_predicate="in_front_of",
            candidate_predicates=["in_front_of", "behind", "same_depth"],
            expert_probs={"in_front_of": 0.88, "behind": 0.08, "same_depth": 0.04},
            amateur_probs={"in_front_of": 0.50, "behind": 0.40, "same_depth": 0.10},
            contrastive_probs={"in_front_of": 0.93, "behind": 0.05, "same_depth": 0.02},
            best_predicate="in_front_of",
            claimed_prob=0.93,
            best_prob=0.93,
            amateur_claimed_prob=0.50,
            hallucination_gap=-0.43,
            antonym_prob=0.05,
        ),
    )
    sens = evaluate_relprm_sensitivity(c2, clean_ev2, ev2, PipelineConfig())
    assert sens["flipped_to_conflict"] is True
    assert sens["delta_p"] < -0.50


def test_local_evpv_catches_3hop_conflict_that_global_evpv_misses() -> None:
    v1 = ClaimVerification(
        claim_id="c1", step_index=1, predicate="has_attribute",
        p_entity=0.95, p_geom=None, p_crd=0.95, reliability_p=0.95,
        local_gate_alpha=compute_evpv_gate(0.95), status="SUPPORTED",
    )
    v2 = ClaimVerification(
        claim_id="c2", step_index=2, predicate="on_left_side",
        p_entity=0.95, p_geom=0.95, p_crd=0.95, reliability_p=0.95,
        local_gate_alpha=compute_evpv_gate(0.95), status="SUPPORTED",
    )
    v3 = ClaimVerification(
        claim_id="c3", step_index=3, predicate="farthest_from",
        p_entity=0.90, p_geom=0.20, p_crd=0.20, reliability_p=0.30,
        local_gate_alpha=compute_evpv_gate(0.30), status="CONFLICT",
        conflict_type="superlative_conflict",
    )
    global_r = compute_global_evpv_reliability([v1, v2, v3])
    # (0.95 * 0.95 * 0.30)^(1/3) ~= 0.647 > 0.45 -> global EVPV misses the local failure!
    assert global_r > 0.60
    assert compute_evpv_gate(global_r) > 0.80
    assert v3.local_gate_alpha < 0.15

    cfg_global = PipelineConfig(verification_mode="global")
    cfg_local = PipelineConfig(verification_mode="local")
    assert select_claims_for_reobservation([v1, v2, v3], global_r, cfg_global) == []
    flagged_local = select_claims_for_reobservation([v1, v2, v3], global_r, cfg_local)
    assert [c.claim_id for c in flagged_local] == ["c3"]

    # EVPV Appendix B.1 neutral safeguard for unclassifiable predicates
    vague = VisualDependencyClaim(
        claim_id="c_vague", step_index=4, claim_type="relation",
        subject="obj", predicate="related_to", obj=None,
    )
    ver_vague = verify_claim_with_evidence(vague, RelationEvidence(claim_id="c_vague"), cfg_local)
    assert ver_vague.reliability_p == 0.5
    assert ver_vague.local_gate_alpha == 0.5
    assert ver_vague.status == "UNCERTAIN"


def test_geometry_protection_prevents_gg_crd_from_flipping_verified_geometry() -> None:
    # Mirrors real regression id=4043: geom=0.90 strongly supports farthest_from,
    # while noisy CRD strongly favors antonym closest_to. Must STAY SUPPORTED!
    claim = VisualDependencyClaim(
        claim_id="c1",
        step_index=1,
        claim_type="relation",
        subject="laptop on desk",
        predicate="farthest_from",
        obj="lying person",
        view="exo",
    )
    ev = RelationEvidence(
        claim_id="c1",
        subject_nodes=[EntityNode(node_id="e1", label="laptop on desk", bbox_norm=[0.1, 0.2, 0.3, 0.4], confidence=0.90)],
        object_nodes=[EntityNode(node_id="e2", label="lying person", bbox_norm=[0.7, 0.5, 0.9, 0.9], confidence=0.90)],
        geometry=PairGeometryEvidence(
            d_2d=0.6, d_depth=0.4, d_raw=1.0, scale_factor=0.6, d_final=0.6,
            tau=0.3, passed_garf=False, dx=-0.6, dy=-0.3, dz=0.4,
            geom_score=0.90, geom_verdict="SUPPORTED", geom_reason="ranks #1 for farthest_from",
        ),
        gg_crd=ContrastiveRelationScore(
            claimed_predicate="farthest_from",
            candidate_predicates=["closest_to", "farthest_from", "intermediate_distance"],
            expert_probs={"closest_to": 0.4, "farthest_from": 0.5, "intermediate_distance": 0.1},
            amateur_probs={"closest_to": 0.05, "farthest_from": 0.95, "intermediate_distance": 0.0},
            contrastive_probs={"closest_to": 0.99, "farthest_from": 0.01, "intermediate_distance": 0.0},
            best_predicate="closest_to",
            claimed_prob=0.01,
            best_prob=0.99,
            amateur_claimed_prob=0.95,
            hallucination_gap=0.94,
            antonym_prob=0.99,
        ),
    )
    ver = verify_claim_with_evidence(claim, ev, PipelineConfig())
    assert ver.status == "SUPPORTED"
    assert ver.conflict_type is None
    assert ver.reliability_p >= 0.70

    # Verify heading canonicalization handles natural phrasings (fixes id=2848 false conflict).
    from hsgg_evpv.checklist import canonicalize_predicate

    assert canonicalize_predicate("facing the camera") == "toward_camera"
    assert canonicalize_predicate("facing away from the camera") == "away_from_camera"
    assert canonicalize_predicate("facing left") == "facing_left"
    assert canonicalize_predicate("facing right") == "facing_right"


def test_natural_cot_parser_prefers_last_answer_and_last_bbox() -> None:
    from hsgg_evpv.checklist import parse_answer_from_text, parse_bbox_from_text

    cot = (
        "Option (a) floor lamp is at [360, 200, 440, 750], and (b) table is at [520, 460, 720, 820]. "
        "Comparing distances, (c) electric kettle is farthest.\n"
        "Final choice: (c) electric kettle at [50, 458, 200, 667]."
    )
    opts = {"a": "floor lamp", "b": "table", "c": "electric kettle", "d": "gas stove"}
    letter, text = parse_answer_from_text(cot, opts)
    assert letter == "c"
    assert text == "(c) electric kettle"
    assert parse_bbox_from_text(cot) == [0.05, 0.458, 0.2, 0.667]


def test_compact_localization_and_truncation_salvage() -> None:
    from hsgg_evpv.hsgg_evidence import parse_entity_localization

    labels = ["mug", "lamp", "book"]
    # 1. Compact format + single flat box tolerance
    compact = '{"mug": [[100, 400, 250, 600]], "lamp": [[260, 350, 380, 650], [700, 300, 820, 600]], "book": [500, 400, 650, 600]}'
    parsed = parse_entity_localization(compact, labels)
    assert len(parsed["mug"]) == 1 and parsed["mug"][0]["bbox_norm"] == [0.1, 0.4, 0.25, 0.6]
    assert len(parsed["lamp"]) == 2
    assert len(parsed["book"]) == 1 and parsed["book"][0]["bbox_norm"] == [0.5, 0.4, 0.65, 0.6]

    # 2. Truncated output cut off mid-entry at max_new_tokens -> must salvage all complete entries
    truncated = '{"mug": [[100, 400, 250, 600]], "lamp": [[260, 350, 380, 650]], "book": [[500, 40'
    salvaged = parse_entity_localization(truncated, labels)
    assert len(salvaged["mug"]) == 1 and salvaged["mug"][0]["bbox_norm"] == [0.1, 0.4, 0.25, 0.6]
    assert len(salvaged["lamp"]) == 1 and salvaged["lamp"][0]["bbox_norm"] == [0.26, 0.35, 0.38, 0.65]
    assert salvaged["book"] == []


def test_binary_on_left_right_side_normalizes_to_relative_predicate() -> None:
    q = SpatialQuestion.from_row(
        {
            "id": 2053,
            "image_path": "kitchen.jpg",
            "view": "exo",
            "hop": "2hop",
            "question": "Which object on the left of the person is on the left side of the image? <choice>(a) cabinet, (b) stove</choice>",
            "answer": "(a) cabinet",
            "bbox": [10.0, 20.0, 50.0, 50.0],
        }
    )
    raw = json.dumps(
        {
            "reasoning_steps": [
                {
                    "step_text": "The cabinet is on the left side of the person.",
                    "visual_dependency": {
                        "type": "position",
                        "subject": "cabinet",
                        "predicate": "on_left_side",
                        "object": "person",
                        "view": "exo",
                    },
                },
                {
                    "step_text": "The cabinet is on the left side of the image.",
                    "visual_dependency": {
                        "type": "position",
                        "subject": "cabinet",
                        "predicate": "on_left_side",
                        "object": "the image",
                        "view": "exo",
                    },
                },
            ],
            "answer": "(a) cabinet",
            "bounding_box": [100, 200, 300, 500],
        }
    )
    out = parse_initial_reasoning(raw, q)
    assert out.claims[0].predicate == "left_of"
    assert out.claims[1].predicate == "on_left_side"
