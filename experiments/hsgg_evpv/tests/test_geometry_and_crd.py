"""Unit tests for geometry utilities, MultihopSpatial IoU, HSGG GA-RF, GG-CRD, and Ego view."""

from __future__ import annotations

import math

from hsgg_evpv.geometry import (
    coco_xywh_to_norm_xyxy,
    compute_garf,
    compute_gg_crd,
    compute_iou,
    evaluate_spatial_geometry,
    extract_box_depth_stats,
    qwen1000_to_norm_xyxy,
)


def test_multihopspatial_iou_matches_official_record() -> None:
    # Real verified row id=2752 from MultihopSpatial predictions.json (640x480, IoU=0.2188).
    gt_norm = coco_xywh_to_norm_xyxy([24.62, 225.47, 85.3, 103.36], 640, 480)
    pred_norm = qwen1000_to_norm_xyxy([106, 576, 165, 697])
    iou = compute_iou(pred_norm, gt_norm)
    assert math.isclose(iou, 0.2188, abs_tol=1e-4)


def test_garf_scale_awareness_preserves_large_objects_and_prunes_small_distant() -> None:
    # Same center separation (0.40), same depth (0.50): large objects should have smaller d_final.
    large_pair = compute_garf(
        [0.05, 0.10, 0.45, 0.70],
        [0.45, 0.10, 0.85, 0.70],
        z_i=0.5,
        z_j=0.5,
        image_size=(1000, 1000),
        tau=0.3,
    )
    small_pair = compute_garf(
        [0.23, 0.38, 0.27, 0.42],
        [0.63, 0.38, 0.67, 0.42],
        z_i=0.5,
        z_j=0.5,
        image_size=(1000, 1000),
        tau=0.3,
    )
    assert large_pair.d_final < small_pair.d_final
    assert large_pair.passed_garf is True

    # Adding a huge depth gap should push d_final over tau=0.3.
    depth_separated = compute_garf(
        [0.23, 0.38, 0.27, 0.42],
        [0.63, 0.38, 0.67, 0.42],
        z_i=0.1,
        z_j=0.9,
        image_size=(1000, 1000),
        tau=0.3,
    )
    assert depth_separated.d_final > small_pair.d_final
    assert depth_separated.passed_garf is False


def test_gg_crd_suppresses_amateur_hallucination_and_enforces_vapc() -> None:
    # Amateur strongly biases toward 'behind' (hallucination); Expert mildly prefers 'behind' over 'in_front_of'
    # due to shared language prior, while visually 'in_front_of' has strong evidence and 'unrelated' is implausible.
    expert_logits = {"in_front_of": 2.0, "behind": 2.2, "unrelated": -3.0}
    amateur_logits = {"in_front_of": -0.5, "behind": 3.0, "unrelated": -4.0}

    crd = compute_gg_crd(
        claimed_predicate="behind",
        expert_logits=expert_logits,
        amateur_logits=amateur_logits,
        alpha=1.0,
        beta=0.1,
        antonym_predicate="in_front_of",
        enabled=True,
    )
    # After subtracting amateur bias, visually grounded 'in_front_of' overtakes hallucinated 'behind'.
    assert crd.best_predicate == "in_front_of"
    assert crd.contrastive_probs["in_front_of"] > crd.contrastive_probs["behind"]
    assert crd.hallucination_gap > 0.3
    # V_apc (beta=0.1) truncates implausible 'unrelated' completely to 0.0.
    assert crd.contrastive_probs["unrelated"] == 0.0


def test_ego_perspective_flips_horizontal_when_facing_camera() -> None:
    anchor_box = [0.40, 0.20, 0.60, 0.80]  # center x = 0.50
    obj_on_image_right = [0.75, 0.30, 0.90, 0.70]  # center x = 0.825 (dx = +0.325)

    # Person facing camera -> their LEFT is image RIGHT.
    ego_left = evaluate_spatial_geometry(
        predicate="left_of",
        subj_box=obj_on_image_right,
        obj_box=anchor_box,
        view="ego",
        ego_heading="toward_camera",
    )
    ego_right = evaluate_spatial_geometry(
        predicate="right_of",
        subj_box=obj_on_image_right,
        obj_box=anchor_box,
        view="ego",
        ego_heading="toward_camera",
    )
    assert ego_left.geom_verdict == "SUPPORTED"
    assert ego_right.geom_verdict == "CONTRADICTED"

    # Person facing away from camera -> their RIGHT is image RIGHT.
    away_right = evaluate_spatial_geometry(
        predicate="right_of",
        subj_box=obj_on_image_right,
        obj_box=anchor_box,
        view="ego",
        ego_heading="away_from_camera",
    )
    assert away_right.geom_verdict == "SUPPORTED"


def test_extract_box_depth_stats_uses_inner_region() -> None:
    # 20x20 depth map: background = 0.95, central object [0.2, 0.2, 0.8, 0.8] core = 0.20 with noisy edge.
    grid = [[0.95 for _ in range(20)] for _ in range(20)]
    for r in range(6, 14):
        for c in range(6, 14):
            grid[r][c] = 0.20
    med, iqr = extract_box_depth_stats(grid, [0.2, 0.2, 0.8, 0.8], inner_ratio=0.6)
    assert med is not None and math.isclose(med, 0.20, abs_tol=1e-6)
    assert iqr is not None and iqr <= 0.05


def test_gg_crd_scale_calibration_and_agreement_gating_prevents_inversion() -> None:
    # Exact reproduction of id=4043 logit-scale blow-up:
    # Expert confidently prefers 'farthest_from' (+2.0 vs +0.5), while text-only Amateur is
    # overconfident in the SAME answer (+6.0 vs -3.0). Naive L_ex + a*(L_ex - L_am) inverted it;
    # scale-calibrated agreement-gated GG-CRD must shrink alpha_eff and KEEP 'farthest_from'!
    crd = compute_gg_crd(
        claimed_predicate="farthest_from",
        expert_logits={"farthest_from": 2.0, "closest_to": 0.5},
        amateur_logits={"farthest_from": 6.0, "closest_to": -3.0},
        alpha=1.0,
        beta=0.1,
        antonym_predicate="closest_to",
        enabled=True,
    )
    assert crd.effective_alpha < 0.10
    assert crd.best_predicate == "farthest_from"
    assert crd.claimed_prob > 0.75
    assert crd.antonym_prob < 0.25

    # When Expert and Amateur DISAGREE, full alpha=1.0 contrast applies and reinforces Expert.
    crd_disagree = compute_gg_crd(
        claimed_predicate="left_of",
        expert_logits={"left_of": 1.8, "right_of": 0.2},
        amateur_logits={"left_of": -1.5, "right_of": 2.5},
        alpha=1.0,
        beta=0.1,
        antonym_predicate="right_of",
        enabled=True,
    )
    assert crd_disagree.effective_alpha == 1.0
    assert crd_disagree.best_predicate == "left_of"
    assert crd_disagree.claimed_prob > crd_disagree.expert_probs["left_of"]
