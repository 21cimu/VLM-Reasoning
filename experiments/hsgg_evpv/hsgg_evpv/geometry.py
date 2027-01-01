"""Geometry utilities, HSGG GA-RF, HSGG GG-CRD, and deterministic 2D/3D/Ego verification."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .schemas import ContrastiveRelationScore, PairGeometryEvidence


def clamp_box_norm(box: Sequence[float]) -> list[float]:
    """Clamp normalized [x1, y1, x2, y2] to [0, 1] and ensure x1 <= x2, y1 <= y2."""
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2)),
    ]


def coco_xywh_to_norm_xyxy(
    bbox_xywh: Sequence[float], width: int, height: int
) -> list[float]:
    """Convert pixel COCO [x, y, w, h] to normalized [x1, y1, x2, y2]."""
    x, y, w, h = (float(bbox_xywh[0]), float(bbox_xywh[1]), float(bbox_xywh[2]), float(bbox_xywh[3]))
    inv_w = 1.0 / max(float(width), 1.0)
    inv_h = 1.0 / max(float(height), 1.0)
    return clamp_box_norm([x * inv_w, y * inv_h, (x + w) * inv_w, (y + h) * inv_h])


def qwen1000_to_norm_xyxy(bbox_1000: Sequence[float]) -> list[float]:
    """Convert [0, 1000] scale (or already normalized [0, 1]) xyxy box to [0, 1]."""
    vals = [float(v) for v in bbox_1000[:4]]
    if max(abs(v) for v in vals) > 1.5:
        vals = [v / 1000.0 for v in vals]
    return clamp_box_norm(vals)


def norm_xyxy_to_qwen1000(bbox_norm: Sequence[float]) -> list[int]:
    """Convert normalized [0, 1] xyxy box to integer [0, 1000] coordinates."""
    clamped = clamp_box_norm(bbox_norm)
    return [int(round(v * 1000.0)) for v in clamped]


def box_center(box_norm: Sequence[float]) -> tuple[float, float]:
    return (0.5 * (box_norm[0] + box_norm[2]), 0.5 * (box_norm[1] + box_norm[3]))


def box_area(box_norm: Sequence[float]) -> float:
    return max(0.0, box_norm[2] - box_norm[0]) * max(0.0, box_norm[3] - box_norm[1])


def compute_iou(box_a: Sequence[float] | None, box_b: Sequence[float] | None) -> float:
    """Compute IoU between two xyxy boxes (normalized or same pixel scale)."""
    if box_a is None or box_b is None or len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def union_box(boxes: Sequence[Sequence[float]], pad: float = 0.08) -> list[float]:
    """Compute a padded normalized union ROI over one or more boxes."""
    valid = [clamp_box_norm(b) for b in boxes if b is not None and len(b) == 4]
    if not valid:
        return [0.0, 0.0, 1.0, 1.0]
    x1 = min(b[0] for b in valid)
    y1 = min(b[1] for b in valid)
    x2 = max(b[2] for b in valid)
    y2 = max(b[3] for b in valid)
    w = max(x2 - x1, 0.08)
    h = max(y2 - y1, 0.08)
    pad_x = max(pad, 0.15 * w)
    pad_y = max(pad, 0.15 * h)
    return clamp_box_norm([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y])


def extract_box_depth_stats(
    depth_map: Any,
    bbox_norm: Sequence[float],
    inner_ratio: float = 0.6,
) -> tuple[float | None, float | None]:
    """Return (median_depth, iqr_depth) from the inner region of a normalized bbox.

    Convention: depth_map values are in [0, 1] where 0.0 = closest to camera, 1.0 = farthest.
    Supports nested Python lists, numpy arrays, or torch tensors without hard dependency.
    """
    if depth_map is None:
        return None, None

    if hasattr(depth_map, "detach"):
        depth_map = depth_map.detach().cpu().tolist()
    elif hasattr(depth_map, "tolist"):
        depth_map = depth_map.tolist()

    if not depth_map or not depth_map[0]:
        return None, None

    height = len(depth_map)
    width = len(depth_map[0])
    x1, y1, x2, y2 = clamp_box_norm(bbox_norm)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half_w = 0.5 * (x2 - x1) * inner_ratio
    half_h = 0.5 * (y2 - y1) * inner_ratio
    ix1 = max(0, min(width - 1, int(math.floor((cx - half_w) * width))))
    ix2 = max(ix1 + 1, min(width, int(math.ceil((cx + half_w) * width))))
    iy1 = max(0, min(height - 1, int(math.floor((cy - half_h) * height))))
    iy2 = max(iy1 + 1, min(height, int(math.ceil((cy + half_h) * height))))

    # Subsample cleanly for large high-res depth maps to stay O(1) fast in pure Python.
    step_y = max(1, (iy2 - iy1) // 24)
    step_x = max(1, (ix2 - ix1) // 24)
    values = [
        float(depth_map[r][c])
        for r in range(iy1, iy2, step_y)
        for c in range(ix1, ix2, step_x)
    ]
    if not values:
        return None, None
    values.sort()
    n = len(values)
    median = values[n // 2] if n % 2 == 1 else 0.5 * (values[n // 2 - 1] + values[n // 2])
    q1 = values[n // 4]
    q3 = values[(3 * n) // 4]
    return median, max(0.0, q3 - q1)


def compute_garf(
    box_i: Sequence[float],
    box_j: Sequence[float],
    z_i: float | None = None,
    z_j: float | None = None,
    image_size: tuple[int, int] = (1000, 1000),
    delta_z: float = 1.0,
    tau: float = 0.3,
) -> PairGeometryEvidence:
    """Compute HSGG Geometry-Aware Relation Filtering (Eq. 3-5) plus pairwise geometry."""
    width = max(float(image_size[0]), 1.0)
    height = max(float(image_size[1]), 1.0)
    bi = clamp_box_norm(box_i)
    bj = clamp_box_norm(box_j)

    cxi, cyi = box_center(bi)
    cxj, cyj = box_center(bj)
    mi_x, mi_y = cxi * width, cyi * height
    mj_x, mj_y = cxj * width, cyj * height

    delta_ij = math.hypot(mi_x - mj_x, mi_y - mj_y)
    img_diag = math.hypot(width, height)
    d_2d = delta_ij / img_diag

    if z_i is not None and z_j is not None:
        d_depth = abs(float(z_i) - float(z_j)) / max(float(delta_z), 1e-6)
        dz: float | None = float(z_i) - float(z_j)
    else:
        d_depth = 0.0
        dz = None

    d_raw = d_2d + d_depth
    si = math.hypot((bi[2] - bi[0]) * width, (bi[3] - bi[1]) * height)
    sj = math.hypot((bj[2] - bj[0]) * width, (bj[3] - bj[1]) * height)
    denom = delta_ij + 0.5 * (si + sj)
    scale_factor = (delta_ij / denom) if denom > 1e-9 else 0.0
    d_final = d_raw * scale_factor

    return PairGeometryEvidence(
        d_2d=round(d_2d, 5),
        d_depth=round(d_depth, 5),
        d_raw=round(d_raw, 5),
        scale_factor=round(scale_factor, 5),
        d_final=round(d_final, 5),
        tau=tau,
        passed_garf=bool(d_final < tau),
        dx=round(cxi - cxj, 5),
        dy=round(cyi - cyj, 5),
        dz=round(dz, 5) if dz is not None else None,
        iou=round(compute_iou(bi, bj), 5),
    )


def stable_softmax(logits: dict[str, float]) -> dict[str, float]:
    """Numerically stable softmax over a label -> logit dict."""
    if not logits:
        return {}
    finite_vals = [v for v in logits.values() if math.isfinite(v)]
    if not finite_vals:
        uniform = 1.0 / len(logits)
        return {k: uniform for k in logits}
    m = max(finite_vals)
    exps = {k: (math.exp(v - m) if math.isfinite(v) else 0.0) for k, v in logits.items()}
    total = sum(exps.values())
    if total <= 0.0:
        uniform = 1.0 / len(logits)
        return {k: uniform for k in logits}
    return {k: v / total for k, v in exps.items()}


def _calibrate_logit_scales(
    expert_logits: dict[str, float],
    amateur_logits: dict[str, float],
    candidates: Sequence[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """Center logits and cap Amateur std to Expert std so sharp text logits cannot drown visual logits."""
    ex_vals = [expert_logits.get(k, 0.0) for k in candidates]
    am_vals = [amateur_logits.get(k, 0.0) for k in candidates]
    n = max(len(candidates), 1)
    ex_mean = sum(ex_vals) / n
    am_mean = sum(am_vals) / n
    ex_centered = {k: expert_logits.get(k, 0.0) - ex_mean for k in candidates}
    am_centered = {k: amateur_logits.get(k, 0.0) - am_mean for k in candidates}

    ex_std = math.sqrt(sum(v * v for v in ex_centered.values()) / n)
    am_std = math.sqrt(sum(v * v for v in am_centered.values()) / n)
    scale_ex = max(ex_std, 1.0)
    scale_am = max(am_std, scale_ex)
    ratio = scale_ex / scale_am  # <= 1.0: dampens overconfident Amateur, never amplifies flat noise
    am_cal = {k: v * ratio for k, v in am_centered.items()}
    return ex_centered, am_cal


def compute_gg_crd(
    claimed_predicate: str,
    expert_logits: dict[str, float],
    amateur_logits: dict[str, float],
    alpha: float = 1.0,
    beta: float = 0.1,
    antonym_predicate: str | None = None,
    enabled: bool = True,
) -> ContrastiveRelationScore:
    """Scale-calibrated, agreement-gated HSGG Contrastive Relation Decoding (Eq. 8-9).

    1) Calibrates Amateur logit scale to <= Expert scale (prevents text-only scale blow-up).
    2) Agreement-gated adaptive weight alpha_eff:
       - If argmax(P_ex) != argmax(P_am): alpha_eff = alpha (full contrast on disagreement).
       - If argmax(P_ex) == argmax(P_am): alpha_eff = alpha * (1 - ex_margin) * TV(P_ex, P_am),
         so confident agreement is never inverted into its antonym while uncertain prior bias is still suppressed.
    3) V_apc = {y | P_ex(y) >= beta * max P_ex}, L_crd = L_ex_cal + alpha_eff * (L_ex_cal - L_am_cal).
    """
    candidates = list(expert_logits.keys())
    p_ex = stable_softmax(expert_logits)
    p_am = stable_softmax({k: amateur_logits.get(k, 0.0) for k in candidates})
    effective_alpha = 0.0

    if not enabled or alpha <= 0.0 or len(candidates) <= 1:
        p_crd = dict(p_ex)
    else:
        top_ex = max(candidates, key=lambda k: p_ex.get(k, 0.0))
        top_am = max(candidates, key=lambda k: p_am.get(k, 0.0))
        if top_ex != top_am:
            effective_alpha = float(alpha)
        else:
            sorted_ex = sorted(p_ex.values(), reverse=True)
            ex_margin = (sorted_ex[0] - sorted_ex[1]) if len(sorted_ex) >= 2 else 1.0
            ex_uncertainty = max(0.0, min(1.0, 1.0 - ex_margin))
            tv_dist = 0.5 * sum(abs(p_ex.get(k, 0.0) - p_am.get(k, 0.0)) for k in candidates)
            effective_alpha = float(alpha) * ex_uncertainty * tv_dist

        ex_cal, am_cal = _calibrate_logit_scales(expert_logits, amateur_logits, candidates)
        max_p_ex = max(p_ex.values()) if p_ex else 0.0
        threshold = beta * max_p_ex
        crd_logits: dict[str, float] = {}
        for k in candidates:
            if p_ex.get(k, 0.0) >= threshold:
                crd_logits[k] = ex_cal[k] + effective_alpha * (ex_cal[k] - am_cal[k])
            else:
                crd_logits[k] = float("-inf")
        p_crd = stable_softmax(crd_logits)

    best_pred = max(p_crd, key=lambda k: p_crd[k]) if p_crd else claimed_predicate
    claimed_prob = p_crd.get(claimed_predicate, 0.0)
    best_prob = p_crd.get(best_pred, 0.0)
    amateur_claimed = p_am.get(claimed_predicate, 0.0)
    antonym_prob = p_crd.get(antonym_predicate, 0.0) if antonym_predicate else 0.0

    return ContrastiveRelationScore(
        claimed_predicate=claimed_predicate,
        candidate_predicates=candidates,
        expert_probs={k: round(v, 5) for k, v in p_ex.items()},
        amateur_probs={k: round(v, 5) for k, v in p_am.items()},
        contrastive_probs={k: round(v, 5) for k, v in p_crd.items()},
        best_predicate=best_pred,
        claimed_prob=round(claimed_prob, 5),
        best_prob=round(best_prob, 5),
        amateur_claimed_prob=round(amateur_claimed, 5),
        hallucination_gap=round(amateur_claimed - claimed_prob, 5),
        antonym_prob=round(antonym_prob, 5),
        effective_alpha=round(effective_alpha, 5),
        enabled=enabled,
    )


def compute_3d_proxy_distance(
    box_a: Sequence[float],
    z_a: float | None,
    box_b: Sequence[float],
    z_b: float | None,
    image_size: tuple[int, int] = (1000, 1000),
    depth_weight: float = 0.85,
) -> float:
    """Proxy 3D distance combining aspect-normalized 2D separation and relative depth."""
    w = max(float(image_size[0]), 1.0)
    h = max(float(image_size[1]), 1.0)
    diag = math.hypot(w, h)
    cxa, cya = box_center(clamp_box_norm(box_a))
    cxb, cyb = box_center(clamp_box_norm(box_b))
    d2 = math.hypot((cxa - cxb) * w, (cya - cyb) * h) / diag
    if z_a is not None and z_b is not None:
        dz = depth_weight * abs(float(z_a) - float(z_b))
        return math.hypot(d2, dz)
    return d2


def _directional_score(signed_delta: float, margin: float = 0.03) -> tuple[float, str]:
    """Map a signed geometric delta (>0 supports claim, <0 contradicts) to (score, verdict)."""
    if signed_delta >= margin:
        conf = min(0.98, 0.72 + 0.26 * min(1.0, (signed_delta - margin) / (4.0 * margin)))
        return round(conf, 4), "SUPPORTED"
    if signed_delta <= -margin:
        conf = max(0.02, 0.28 - 0.26 * min(1.0, (-signed_delta - margin) / (4.0 * margin)))
        return round(conf, 4), "CONTRADICTED"
    return 0.5, "NEUTRAL"


def compute_depth_range(depth_map: Any) -> float:
    """Return scene depth span delta_Z = max(Z) - min(Z) for HSGG GA-RF Eq. (3)."""
    if depth_map is None:
        return 1.0
    if hasattr(depth_map, "detach"):
        depth_map = depth_map.detach().cpu().tolist()
    elif hasattr(depth_map, "tolist"):
        depth_map = depth_map.tolist()
    if not depth_map or not depth_map[0]:
        return 1.0
    h = len(depth_map)
    w = len(depth_map[0])
    step_y = max(1, h // 32)
    step_x = max(1, w // 32)
    vals = [float(depth_map[r][c]) for r in range(0, h, step_y) for c in range(0, w, step_x)]
    if not vals:
        return 1.0
    span = max(vals) - min(vals)
    return span if span > 1e-6 else 1.0


def evaluate_spatial_geometry(
    predicate: str,
    subj_box: Sequence[float],
    obj_box: Sequence[float] | None = None,
    subj_z: float | None = None,
    obj_z: float | None = None,
    view: str = "exo",
    ego_heading: str | None = None,
    image_size: tuple[int, int] = (1000, 1000),
    delta_z: float = 1.0,
    tau: float = 0.3,
) -> PairGeometryEvidence:
    """Evaluate geometric consistency of a spatial predicate under Exo or Ego view."""
    sb = clamp_box_norm(subj_box)
    s_cx, s_cy = box_center(sb)

    # Unary image-frame predicates (no reference object box required).
    if obj_box is None:
        geom = PairGeometryEvidence(
            d_2d=0.0,
            d_depth=0.0,
            d_raw=0.0,
            scale_factor=0.0,
            d_final=0.0,
            tau=tau,
            passed_garf=True,
            dx=round(s_cx - 0.5, 5),
            dy=round(s_cy - 0.5, 5),
            dz=None,
            iou=0.0,
            ego_heading=ego_heading,
        )
        unary_deltas = {
            "on_left_side": 0.5 - s_cx,
            "on_right_side": s_cx - 0.5,
            "on_top_side": 0.5 - s_cy,
            "on_bottom_side": s_cy - 0.5,
        }
        if predicate in unary_deltas:
            score, verdict = _directional_score(unary_deltas[predicate], margin=0.04)
            geom.geom_score = score
            geom.geom_verdict = verdict
            geom.geom_reason = f"subject center=({s_cx:.2f},{s_cy:.2f}) vs image center for {predicate}"
        else:
            geom.geom_score = None
            geom.geom_verdict = "NEUTRAL"
            geom.geom_reason = f"unary geometry not determinable for {predicate}"
        return geom

    geom = compute_garf(
        sb, obj_box, z_i=subj_z, z_j=obj_z, image_size=image_size, delta_z=delta_z, tau=tau
    )
    geom.ego_heading = ego_heading
    dx, dy, dz = geom.dx, geom.dy, geom.dz

    # Vertical relations are invariant to horizontal ego-heading flips.
    if predicate in {"above", "higher_than", "highest"}:
        score, verdict = _directional_score(-dy, margin=0.03)
        geom.geom_score, geom.geom_verdict = score, verdict
        geom.geom_reason = f"dy={dy:+.3f} (negative means subject is higher in image)"
        return geom
    if predicate in {"below", "lower_than", "lowest"}:
        score, verdict = _directional_score(dy, margin=0.03)
        geom.geom_score, geom.geom_verdict = score, verdict
        geom.geom_reason = f"dy={dy:+.3f} (positive means subject is lower in image)"
        return geom

    # Horizontal & depth relations depend on Exo vs Ego perspective.
    if view == "ego" and predicate in {"left_of", "right_of", "in_front_of", "behind"}:
        if ego_heading is None or ego_heading == "unknown":
            geom.geom_score = None
            geom.geom_verdict = "NEUTRAL"
            geom.geom_reason = "ego view requires anchor heading before geometric left/right/front/back decision"
            return geom

        sign = 1.0 if predicate in {"right_of", "behind"} else -1.0
        if ego_heading == "toward_camera":
            # Facing camera: person's left is image RIGHT (+dx); person's front is CLOSER to camera (-dz).
            if predicate in {"left_of", "right_of"}:
                signed = (-dx) if predicate == "right_of" else (+dx)
                score, verdict = _directional_score(signed, margin=0.03)
                geom.geom_score, geom.geom_verdict = score, verdict
                geom.geom_reason = f"ego(toward_camera) flips image x: dx={dx:+.3f} for {predicate}"
                return geom
            if dz is not None:
                signed = (-dz) if predicate == "in_front_of" else (+dz)
                score, verdict = _directional_score(signed, margin=0.08)
                geom.geom_score, geom.geom_verdict = score, verdict
                geom.geom_reason = f"ego(toward_camera) depth: dz={dz:+.3f} for {predicate}"
                return geom
        elif ego_heading == "away_from_camera":
            # Facing away: person's left matches image LEFT (-dx); person's front is FARTHER (+dz).
            if predicate in {"left_of", "right_of"}:
                signed = (+dx) if predicate == "right_of" else (-dx)
                score, verdict = _directional_score(signed, margin=0.03)
                geom.geom_score, geom.geom_verdict = score, verdict
                geom.geom_reason = f"ego(away_from_camera) keeps image x: dx={dx:+.3f} for {predicate}"
                return geom
            if dz is not None:
                signed = (+dz) if predicate == "in_front_of" else (-dz)
                score, verdict = _directional_score(signed, margin=0.08)
                geom.geom_score, geom.geom_verdict = score, verdict
                geom.geom_reason = f"ego(away_from_camera) depth: dz={dz:+.3f} for {predicate}"
                return geom
        elif ego_heading in {"facing_left", "facing_right"}:
            # Facing left -> front is image LEFT (-dx), left is CLOSER (-dz).
            # Facing right -> front is image RIGHT (+dx), left is FARTHER (+dz).
            dir_x = -1.0 if ego_heading == "facing_left" else 1.0
            if predicate in {"in_front_of", "behind"}:
                signed = (dx * dir_x) if predicate == "in_front_of" else (-dx * dir_x)
                score, verdict = _directional_score(signed, margin=0.03)
                geom.geom_score, geom.geom_verdict = score, verdict
                geom.geom_reason = f"ego({ego_heading}) lateral front/back: dx={dx:+.3f} for {predicate}"
                return geom
            if dz is not None:
                # For facing_left: left is -dz (closer); for facing_right: left is +dz (farther).
                left_signed = (-dz) if ego_heading == "facing_left" else (+dz)
                signed = left_signed if predicate == "left_of" else -left_signed
                score, verdict = _directional_score(signed, margin=0.08)
                geom.geom_score, geom.geom_verdict = score, verdict
                geom.geom_reason = f"ego({ego_heading}) depth left/right: dz={dz:+.3f} for {predicate}"
                return geom
        _ = sign
        geom.geom_score = None
        geom.geom_verdict = "NEUTRAL"
        geom.geom_reason = f"insufficient depth for ego({ego_heading}) {predicate}"
        return geom

    # Standard Exo-centric camera frame
    if predicate == "left_of":
        score, verdict = _directional_score(-dx, margin=0.03)
        geom.geom_score, geom.geom_verdict = score, verdict
        geom.geom_reason = f"exo dx={dx:+.3f} (negative means left_of)"
        return geom
    if predicate == "right_of":
        score, verdict = _directional_score(dx, margin=0.03)
        geom.geom_score, geom.geom_verdict = score, verdict
        geom.geom_reason = f"exo dx={dx:+.3f} (positive means right_of)"
        return geom
    if predicate == "in_front_of":
        if dz is not None:
            score, verdict = _directional_score(-dz, margin=0.08)
            geom.geom_score, geom.geom_verdict = score, verdict
            geom.geom_reason = f"exo dz={dz:+.3f} (negative means closer/in_front_of)"
            return geom
        geom.geom_score = None
        geom.geom_verdict = "NEUTRAL"
        geom.geom_reason = "no depth available for in_front_of"
        return geom
    if predicate == "behind":
        if dz is not None:
            score, verdict = _directional_score(dz, margin=0.08)
            geom.geom_score, geom.geom_verdict = score, verdict
            geom.geom_reason = f"exo dz={dz:+.3f} (positive means farther/behind)"
            return geom
        geom.geom_score = None
        geom.geom_verdict = "NEUTRAL"
        geom.geom_reason = "no depth available for behind"
        return geom
    if predicate in {"on", "holding", "wearing", "touching", "inside", "next_to", "near"}:
        if geom.passed_garf:
            geom.geom_score = round(max(0.55, 0.90 - geom.d_final), 4)
            geom.geom_verdict = "SUPPORTED"
            geom.geom_reason = f"GA-RF passed (d_final={geom.d_final:.3f} < tau={tau})"
        else:
            geom.geom_score = round(max(0.05, 0.40 - 0.5 * (geom.d_final - tau)), 4)
            geom.geom_verdict = "CONTRADICTED"
            geom.geom_reason = f"GA-RF pruned distant pair (d_final={geom.d_final:.3f} >= tau={tau})"
        return geom

    geom.geom_score = None
    geom.geom_verdict = "NEUTRAL"
    geom.geom_reason = f"predicate '{predicate}' relies on visual/contrastive evidence"
    return geom
