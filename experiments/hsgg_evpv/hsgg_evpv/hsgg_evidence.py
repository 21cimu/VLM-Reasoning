"""Stage 2: On-Demand HSGG visual evidence builder (BHEP + Depth/GA-RF + GG-CRD)."""

from __future__ import annotations

import re
from typing import Any, Protocol, Sequence

from PIL import Image, ImageDraw

from .checklist import (
    PREDICATE_DESCRIPTIONS,
    canonicalize_predicate,
    extract_json_object,
    get_antonym,
    get_contrast_predicates,
    is_camera_viewer,
    is_geometric_predicate,
)
from .geometry import (
    box_center,
    clamp_box_norm,
    compute_3d_proxy_distance,
    compute_depth_range,
    compute_gg_crd,
    compute_iou,
    evaluate_spatial_geometry,
    extract_box_depth_stats,
    norm_xyxy_to_qwen1000,
    qwen1000_to_norm_xyxy,
    union_box,
)
from .schemas import (
    ContrastiveRelationScore,
    EntityNode,
    InitialReasoningOutput,
    PairGeometryEvidence,
    PipelineConfig,
    RelationEvidence,
    SpatialQuestion,
    VisualDependencyClaim,
)


class VLMBackend(Protocol):
    """Minimal frozen VLM interface supporting text generation and option-logit scoring."""

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int = 512,
    ) -> str: ...

    def score_option_logits(
        self,
        image: Image.Image | None,
        prompt: str,
        option_letters: Sequence[str],
    ) -> dict[str, float]: ...


class DepthBackend(Protocol):
    """Monocular depth estimator returning normalized [0, 1] distance map (0=close, 1=far)."""

    def predict_depth(self, image: Image.Image) -> Any: ...


class DetectorBackend(Protocol):
    """Pluggable open-vocabulary detector backend (default: NativeVLMDetector)."""

    def localize(
        self,
        image: Image.Image,
        labels: Sequence[str],
    ) -> dict[str, list[dict[str, Any]]]: ...


def crop_normalized_region(
    image: Image.Image,
    bbox_norm: Sequence[float],
    min_size: int = 32,
) -> Image.Image:
    """Crop a normalized [x1, y1, x2, y2] box from a PIL image safely."""
    w, h = image.size
    x1, y1, x2, y2 = clamp_box_norm(bbox_norm)
    px1 = max(0, min(w - 1, int(round(x1 * w))))
    py1 = max(0, min(h - 1, int(round(y1 * h))))
    px2 = max(px1 + 1, min(w, int(round(x2 * w))))
    py2 = max(py1 + 1, min(h, int(round(y2 * h))))
    crop = image.crop((px1, py1, px2, py2))
    if crop.width < min_size or crop.height < min_size:
        scale = max(min_size / max(crop.width, 1), min_size / max(crop.height, 1))
        crop = crop.resize(
            (max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale)))),
            Image.Resampling.BICUBIC,
        )
    return crop


def draw_labeled_boxes_on_crop(
    image: Image.Image,
    roi_norm: Sequence[float],
    labeled_boxes: Sequence[tuple[str, Sequence[float], tuple[int, int, int]]],
) -> Image.Image:
    """Crop ROI and draw colored labeled bounding boxes mapped into crop coordinates."""
    w, h = image.size
    rx1, ry1, rx2, ry2 = clamp_box_norm(roi_norm)
    px1, py1 = int(round(rx1 * w)), int(round(ry1 * h))
    px2, py2 = max(px1 + 1, int(round(rx2 * w))), max(py1 + 1, int(round(ry2 * h)))
    crop = image.crop((px1, py1, px2, py2)).convert("RGB")
    cw, ch = crop.size
    draw = ImageDraw.Draw(crop)
    line_w = max(2, min(4, int(round(min(cw, ch) / 140))))

    for tag, box_norm, color in labeled_boxes:
        bx1, by1, bx2, by2 = clamp_box_norm(box_norm)
        cx1 = max(0, min(cw - 1, int(round((bx1 * w) - px1))))
        cy1 = max(0, min(ch - 1, int(round((by1 * h) - py1))))
        cx2 = max(cx1 + 1, min(cw - 1, int(round((bx2 * w) - px1))))
        cy2 = max(cy1 + 1, min(ch - 1, int(round((by2 * h) - py1))))
        draw.rectangle([cx1, cy1, cx2, cy2], outline=color, width=line_w)
        # Draw compact tag banner above or inside top-left corner of the box.
        banner_h = 16
        banner_w = min(cw - cx1, max(24, len(tag) * 7 + 8))
        ty1 = max(0, cy1 - banner_h) if cy1 >= banner_h else cy1
        draw.rectangle([cx1, ty1, min(cw - 1, cx1 + banner_w), min(ch - 1, ty1 + banner_h)], fill=color)
        draw.text((cx1 + 3, ty1 + 2), tag, fill=(255, 255, 255))
    return crop


class NativeVLMDetector:
    """Training-free BHEP entity localizer reusing the frozen VLM's native grounding."""

    def __init__(self, vlm: VLMBackend) -> None:
        self.vlm = vlm
        self.call_count = 0

    def localize(
        self,
        image: Image.Image,
        labels: Sequence[str],
    ) -> dict[str, list[dict[str, Any]]]:
        unique = [lbl.strip() for lbl in dict.fromkeys(labels) if lbl and lbl.strip()]
        if not unique:
            return {}
        prompt = (
            "Locate every visible instance in the image for each label below.\n"
            "If multiple instances match a label, include all of their boxes; if absent, use [].\n"
            f"Labels: {unique}\n\n"
            "Return ONLY a compact JSON object mapping each exact label to a list of [x1, y1, x2, y2] boxes in [0, 1000]:\n"
            '{"label_1": [[x1, y1, x2, y2]], "label_2": [[x1, y1, x2, y2], [x1, y1, x2, y2]]}\n'
        )
        raw = self.vlm.generate(image, prompt, max_new_tokens=512)
        self.call_count += 1
        return parse_entity_localization(raw, unique)


def parse_entity_localization(
    raw_text: str, requested_labels: Sequence[str]
) -> dict[str, list[dict[str, Any]]]:
    """Parse compact or verbose JSON detections (with truncation-safe regex recovery)."""
    results: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in requested_labels}
    lower_map = {lbl.lower(): lbl for lbl in requested_labels}

    def _match_label(raw_lbl: str) -> str | None:
        m = lower_map.get(raw_lbl.lower())
        if m is not None:
            return m
        for req in requested_labels:
            if req.lower() in raw_lbl.lower() or raw_lbl.lower() in req.lower():
                return req
        return None

    payload = extract_json_object(raw_text)
    if payload is None:
        # Truncation-safe recovery: salvage any complete "label": [[x1,y1,x2,y2], ...] entries
        # emitted before a possible token cap without making extra VLM calls.
        entry_pat = re.compile(r'"([^"]+)"\s*:\s*(\[\s*\[[^\]]+\](?:\s*,\s*\[[^\]]+\])*\s*\])')
        box_pat = re.compile(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
        )
        for raw_lbl, boxes_str in entry_pat.findall(raw_text or ""):
            matched = _match_label(raw_lbl.strip())
            if matched is None:
                continue
            for m in box_pat.finditer(boxes_str):
                vals = [float(m.group(i)) for i in range(1, 5)]
                results[matched].append(
                    {"bbox_norm": qwen1000_to_norm_xyxy(vals), "attributes": [], "confidence": 0.85}
                )
        return results

    raw_entities = payload.get("entities")
    if isinstance(raw_entities, list):
        items = raw_entities
    elif isinstance(payload, dict):
        items = [{"label": k, "instances": v} for k, v in payload.items() if k != "entities"]
    else:
        items = []

    for item in items:
        if not isinstance(item, dict):
            continue
        raw_lbl = str(item.get("label", "")).strip()
        if not raw_lbl:
            continue
        matched_lbl = _match_label(raw_lbl)
        if matched_lbl is None:
            continue

        raw_insts = item.get("instances")
        if raw_insts is None and "bbox" in item:
            raw_insts = [item]
        if isinstance(raw_insts, list) and len(raw_insts) == 4 and all(isinstance(v, (int, float)) for v in raw_insts):
            # Tolerate single flat box {"label": [x1, y1, x2, y2]}
            raw_insts = [raw_insts]
        if not isinstance(raw_insts, list):
            continue

        for inst in raw_insts:
            if isinstance(inst, list) and len(inst) == 4:
                try:
                    bbox_norm = qwen1000_to_norm_xyxy([float(v) for v in inst])
                except (TypeError, ValueError):
                    continue
                results[matched_lbl].append(
                    {"bbox_norm": bbox_norm, "attributes": [], "confidence": 0.85}
                )
            elif isinstance(inst, dict):
                raw_box = inst.get("bbox") or inst.get("bounding_box") or inst.get("box")
                if not (isinstance(raw_box, list) and len(raw_box) == 4):
                    continue
                try:
                    bbox_norm = qwen1000_to_norm_xyxy([float(v) for v in raw_box])
                except (TypeError, ValueError):
                    continue
                attrs = inst.get("attributes") or []
                if isinstance(attrs, str):
                    attrs = [attrs]
                elif not isinstance(attrs, list):
                    attrs = []
                desc = inst.get("description")
                if isinstance(desc, str) and desc.strip():
                    attrs = list(attrs) + [desc.strip()]
                try:
                    conf = float(inst.get("confidence", 0.85))
                except (TypeError, ValueError):
                    conf = 0.85
                results[matched_lbl].append(
                    {
                        "bbox_norm": bbox_norm,
                        "attributes": [str(a).strip() for a in attrs if str(a).strip()],
                        "confidence": max(0.0, min(1.0, conf)),
                    }
                )
    return results


def _normalize_label_key(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower())


def _lookup_nodes(
    entities: dict[str, list[EntityNode]],
    label: str | None,
) -> list[EntityNode]:
    if not label:
        return []
    key = _normalize_label_key(label)
    if key in entities and entities[key]:
        return entities[key]
    # Fuzzy token overlap fallback (EVPV-style Jaccard >= 0.5).
    q_tokens = set(re.findall(r"[a-z0-9]+", key))
    if not q_tokens:
        return []
    best_nodes: list[EntityNode] = []
    best_score = 0.0
    for k, nodes in entities.items():
        if not nodes:
            continue
        k_tokens = set(re.findall(r"[a-z0-9]+", k))
        if not k_tokens:
            continue
        jacc = len(q_tokens & k_tokens) / len(q_tokens | k_tokens)
        if jacc > best_score and jacc >= 0.5:
            best_score = jacc
            best_nodes = nodes
    return best_nodes


def _select_primary_node(
    nodes: list[EntityNode],
    hint_bbox_norm: list[float] | None = None,
) -> EntityNode | None:
    if not nodes:
        return None
    if len(nodes) == 1:
        return nodes[0]
    if hint_bbox_norm is not None:
        return max(nodes, key=lambda n: (compute_iou(n.bbox_norm, hint_bbox_norm), n.confidence))
    return max(nodes, key=lambda n: n.confidence)


class OnDemandHSGGBuilder:
    """Checklist-driven HSGG visual evidence builder (BHEP + Depth/GA-RF + GG-CRD)."""

    def __init__(
        self,
        vlm: VLMBackend,
        depth_backend: DepthBackend | None = None,
        detector: DetectorBackend | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.vlm = vlm
        self.depth_backend = depth_backend
        self.detector = detector or NativeVLMDetector(vlm)
        self.config = config or PipelineConfig()
        self.vlm_calls = 0

    def _collect_required_labels(
        self,
        question: SpatialQuestion,
        initial: InitialReasoningOutput,
    ) -> list[str]:
        labels: list[str] = []
        # Include all 4 MCQ options for candidate comparison & disambiguation.
        for opt_text in question.options.values():
            if opt_text.strip():
                labels.append(opt_text.strip())
        # Include resolved ego anchor explicitly so perspective heading is always grounded.
        if initial.ego_anchor and initial.ego_anchor.strip():
            labels.append(initial.ego_anchor.strip())
        # Include all entities named in EVPV visual dependency claims.
        for claim in initial.claims:
            if claim.subject.strip():
                labels.append(claim.subject.strip())
            if claim.obj and claim.claim_type != "attribute":
                labels.append(claim.obj.strip())
            if claim.ref_anchor:
                labels.append(claim.ref_anchor.strip())
            for cand in claim.candidates:
                if cand.strip():
                    labels.append(cand.strip())
        # Deduplicate case-insensitively while preserving first wording; never send camera-self pronouns to detector.
        dedup: list[str] = []
        seen: set[str] = set()
        for lbl in labels:
            key = _normalize_label_key(lbl)
            if (
                key
                and key not in seen
                and not is_camera_viewer(key)
                and key not in {"image", "him", "her", "them"}
            ):
                seen.add(key)
                dedup.append(lbl)
        return dedup

    def build_entities(
        self,
        image: Image.Image,
        question: SpatialQuestion,
        initial: InitialReasoningOutput,
    ) -> tuple[dict[str, list[EntityNode]], Any]:
        """Run on-demand BHEP localization + single-pass depth estimation."""
        labels = self._collect_required_labels(question, initial)
        raw_dets = self.detector.localize(image, labels)
        if isinstance(self.detector, NativeVLMDetector):
            self.vlm_calls += 1

        depth_map = self.depth_backend.predict_depth(image) if self.depth_backend is not None else None
        entities: dict[str, list[EntityNode]] = {}
        node_counter = 0

        for lbl in labels:
            key = _normalize_label_key(lbl)
            insts = raw_dets.get(lbl, [])
            nodes: list[EntityNode] = []
            is_multi = len(insts) > 1
            for inst in insts:
                node_counter += 1
                bbox_norm = clamp_box_norm(inst["bbox_norm"])
                z_med, z_iqr = extract_box_depth_stats(depth_map, bbox_norm)
                nodes.append(
                    EntityNode(
                        node_id=f"e{node_counter}",
                        label=lbl,
                        bbox_norm=bbox_norm,
                        depth_median=round(z_med, 5) if z_med is not None else None,
                        depth_iqr=round(z_iqr, 5) if z_iqr is not None else None,
                        level=1,
                        attributes=list(inst.get("attributes", [])),
                        confidence=float(inst.get("confidence", 0.85)),
                        source="vlm_native" if isinstance(self.detector, NativeVLMDetector) else "external_detector",
                        is_ambiguous_multi_instance=is_multi,
                    )
                )
            entities[key] = nodes

        # Anchor fallback: if the chosen answer has an initial bbox but wasn't localized, add it.
        if initial.answer_letter and initial.pred_bbox_norm is not None:
            chosen_lbl = question.options.get(initial.answer_letter, "")
            chosen_key = _normalize_label_key(chosen_lbl)
            if chosen_key and not entities.get(chosen_key):
                node_counter += 1
                z_med, z_iqr = extract_box_depth_stats(depth_map, initial.pred_bbox_norm)
                entities[chosen_key] = [
                    EntityNode(
                        node_id=f"e{node_counter}",
                        label=chosen_lbl,
                        bbox_norm=clamp_box_norm(initial.pred_bbox_norm),
                        depth_median=round(z_med, 5) if z_med is not None else None,
                        depth_iqr=round(z_iqr, 5) if z_iqr is not None else None,
                        level=1,
                        confidence=0.65,
                        source="initial_pred_fallback",
                    )
                ]
        return entities, depth_map

    def _query_bottom_up_attribute(
        self,
        image: Image.Image,
        node: EntityNode,
        expected_attribute: str,
    ) -> float:
        """BHEP bottom-up attribute verification on localized entity patch."""
        # Fast lexical check if localization already extracted matching attributes.
        attr_tokens = set(re.findall(r"[a-z0-9]+", expected_attribute.lower()))
        node_tokens = set(re.findall(r"[a-z0-9]+", " ".join([node.label] + node.attributes).lower()))
        if attr_tokens and len(attr_tokens & node_tokens) / len(attr_tokens) >= 0.8:
            return 0.90

        if not self.config.enable_bhep_attributes:
            return 0.50

        patch = crop_normalized_region(image, union_box([node.bbox_norm], pad=0.05))
        prompt = (
            f"Inspect this cropped image of '{node.label}'.\n"
            f"Does this object visually match the attribute '{expected_attribute}'?\n"
            "Choices:\n"
            "(A) Yes, clearly matches the attribute\n"
            "(B) No, contradicts or lacks the attribute\n"
            "(C) Unclear / occluded\n"
            "Answer with a single uppercase letter (A, B, or C) only, with no parentheses or extra text:"
        )
        logits = self.vlm.score_option_logits(patch, prompt, ["A", "B", "C"])
        self.vlm_calls += 1
        crd = compute_gg_crd(
            claimed_predicate="yes",
            expert_logits={"yes": logits.get("A", 0.0), "no": logits.get("B", 0.0), "unclear": logits.get("C", 0.0)},
            amateur_logits={"yes": 0.0, "no": 0.0, "unclear": 0.0},
            enabled=False,
        )
        yes_p = crd.expert_probs.get("yes", 0.5)
        no_p = crd.expert_probs.get("no", 0.0)
        if yes_p >= 0.65:
            node.attributes.append(expected_attribute)
            return round(yes_p, 4)
        if no_p >= 0.65:
            return round(1.0 - no_p, 4)
        return round(0.5 * yes_p + 0.25, 4)

    def _expand_bhep_hierarchy(
        self,
        image: Image.Image,
        parent: EntityNode,
        depth_map: Any,
        next_node_id: int,
    ) -> list[EntityNode]:
        """HSGG BHEP Eq. (1)-(2): Top-down sub-part expansion + bottom-up attribute propagation."""
        if self.config.bhep_max_depth < 2 or not self.config.enable_bhep_attributes:
            return []
        roi = union_box([parent.bbox_norm], pad=0.06)
        patch = crop_normalized_region(image, roi)
        prompt = (
            f"Inspect this cropped view of '{parent.label}'.\n"
            "List up to 3 salient constituent parts or held/worn sub-objects (e.g., clothing, glasses, bowl, handle) "
            "with their bounding boxes in [0, 1000] crop coordinates and concise visual attributes.\n"
            "Return ONLY a valid JSON object:\n"
            '{"parts": [{"label": "part name", "bbox": [x1, y1, x2, y2], "attributes": ["color/shape"]}], '
            '"parent_attributes": ["concise visual attribute"]}\n'
        )
        raw = self.vlm.generate(patch, prompt, max_new_tokens=256)
        self.vlm_calls += 1
        payload = extract_json_object(raw) or {}

        rx1, ry1, rx2, ry2 = roi
        rw = max(rx2 - rx1, 1e-6)
        rh = max(ry2 - ry1, 1e-6)
        children: list[EntityNode] = []
        raw_parts = payload.get("parts") if isinstance(payload.get("parts"), list) else []

        for part in raw_parts[:3]:
            if not isinstance(part, dict):
                continue
            plabel = str(part.get("label", "")).strip()
            pbox = part.get("bbox")
            if not plabel or not (isinstance(pbox, list) and len(pbox) == 4):
                continue
            local_norm = qwen1000_to_norm_xyxy(pbox)
            # Project child box from cropped ROI coordinates back into full-image normalized space.
            full_box = clamp_box_norm(
                [
                    rx1 + local_norm[0] * rw,
                    ry1 + local_norm[1] * rh,
                    rx1 + local_norm[2] * rw,
                    ry1 + local_norm[3] * rh,
                ]
            )
            pattrs = part.get("attributes") or []
            if isinstance(pattrs, str):
                pattrs = [pattrs]
            pattrs_clean = [str(a).strip() for a in pattrs if str(a).strip()]
            z_med, z_iqr = extract_box_depth_stats(depth_map, full_box)
            child = EntityNode(
                node_id=f"e{next_node_id + len(children)}",
                label=plabel,
                bbox_norm=full_box,
                depth_median=round(z_med, 5) if z_med is not None else parent.depth_median,
                depth_iqr=round(z_iqr, 5) if z_iqr is not None else None,
                level=parent.level + 1,
                parent_id=parent.node_id,
                attributes=pattrs_clean,
                confidence=round(min(0.95, parent.confidence), 4),
                source="bhep_top_down",
            )
            children.append(child)

        # Bottom-Up Attribute Reasoning (HSGG Eq. 2): propagate leaf/child attributes upward to parent.
        propagated: list[str] = []
        raw_parent_attrs = payload.get("parent_attributes")
        if isinstance(raw_parent_attrs, list):
            propagated.extend(str(a).strip() for a in raw_parent_attrs if str(a).strip())
        for child in children:
            attr_desc = f"{child.label}: {', '.join(child.attributes)}" if child.attributes else child.label
            propagated.append(attr_desc)
        existing_lower = {a.lower() for a in parent.attributes}
        for attr in propagated:
            if attr.lower() not in existing_lower:
                parent.attributes.append(attr)
                existing_lower.add(attr.lower())
        return children

    def _needs_bhep_expansion(
        self,
        node: EntityNode,
        claims: Sequence[VisualDependencyClaim],
    ) -> bool:
        """Trigger Level-2 part expansion strictly on demand (multi-instance or explicit attribute check)."""
        if self.config.bhep_max_depth < 2 or not self.config.enable_bhep_attributes:
            return False
        if node.is_ambiguous_multi_instance:
            return True
        node_key = _normalize_label_key(node.label)
        for c in claims:
            if c.claim_type == "attribute" and _normalize_label_key(c.subject) == node_key:
                return True
        return False

    def _estimate_ego_heading(
        self,
        image: Image.Image,
        anchor_node: EntityNode,
    ) -> tuple[str, ContrastiveRelationScore]:
        """Estimate reference anchor's facing direction using localized crop + GG-CRD."""
        candidates = ["toward_camera", "away_from_camera", "facing_left", "facing_right"]
        letters = ["A", "B", "C", "D"]
        letter_to_pred = dict(zip(letters, candidates))
        options_block = "\n".join(
            f"({ltr}) {PREDICATE_DESCRIPTIONS[pred]}" for ltr, pred in letter_to_pred.items()
        )
        patch = crop_normalized_region(image, union_box([anchor_node.bbox_norm], pad=0.08))
        expert_prompt = (
            f"Look closely at the cropped person/object '{anchor_node.label}'.\n"
            "Which direction is this person/object facing?\n"
            f"{options_block}\n"
            "Answer with a single uppercase letter (A, B, C, or D) only, with no parentheses or extra text:"
        )
        amateur_prompt = (
            f"Based ONLY on coarse box coordinates {norm_xyxy_to_qwen1000(anchor_node.bbox_norm)} "
            f"and depth {anchor_node.depth_median} (without seeing the image), guess which direction "
            f"'{anchor_node.label}' is facing:\n{options_block}\n"
            "Answer with a single uppercase letter (A, B, C, or D) only, with no parentheses or extra text:"
        )
        ex_raw = self.vlm.score_option_logits(patch, expert_prompt, letters)
        self.vlm_calls += 1
        if self.config.enable_gg_crd:
            am_raw = self.vlm.score_option_logits(None, amateur_prompt, letters)
            self.vlm_calls += 1
        else:
            am_raw = {l: 0.0 for l in letters}

        ex_logits = {letter_to_pred[l]: ex_raw.get(l, 0.0) for l in letters}
        am_logits = {letter_to_pred[l]: am_raw.get(l, 0.0) for l in letters}
        crd = compute_gg_crd(
            claimed_predicate="toward_camera",
            expert_logits=ex_logits,
            amateur_logits=am_logits,
            alpha=self.config.crd_alpha,
            beta=self.config.crd_beta,
            enabled=self.config.enable_gg_crd,
        )
        return crd.best_predicate, crd

    def _run_gg_crd_for_claim(
        self,
        image: Image.Image,
        claim: VisualDependencyClaim,
        subj_node: EntityNode,
        obj_node: EntityNode | None,
        ego_heading: str | None = None,
        competing_nodes: Sequence[EntityNode] = (),
    ) -> ContrastiveRelationScore:
        """Run HSGG GG-CRD contrasting Expert (localized visual crop) vs Amateur (geometry only)."""
        candidates = get_contrast_predicates(claim.predicate)
        claimed = canonicalize_predicate(claim.predicate)
        if claimed not in candidates:
            candidates = [claimed] + candidates
        letters = [chr(ord("A") + i) for i in range(len(candidates))]
        letter_to_pred = dict(zip(letters, candidates))

        options_block = "\n".join(
            f"({ltr}) {PREDICATE_DESCRIPTIONS.get(pred, pred.replace('_', ' '))}"
            for ltr, pred in letter_to_pred.items()
        )
        view_desc = (
            f"from the perspective of '{claim.ref_anchor}' (facing: {ego_heading or 'determine from image'})"
            if claim.view == "ego" and claim.ref_anchor
            else "from the camera/image viewpoint"
        )

        # Include competing candidates in ROI & geometry context for superlative predicates.
        extra_boxes: list[tuple[str, list[float], tuple[int, int, int]]] = []
        extra_geom_lines: list[str] = []
        extra_geom_2d_lines: list[str] = []
        seen_ids = {subj_node.node_id} | ({obj_node.node_id} if obj_node is not None else set())
        if claimed in {"closest_to", "farthest_from", "closer_to", "farther_from", "highest", "lowest"}:
            c_idx = 0
            for cnode in competing_nodes:
                if cnode.node_id in seen_ids:
                    continue
                seen_ids.add(cnode.node_id)
                c_idx += 1
                extra_boxes.append((f"C{c_idx}: {cnode.label[:14]}", cnode.bbox_norm, (22, 163, 74)))
                extra_geom_lines.append(
                    f"Candidate [C{c_idx}] '{cnode.label}': bbox={norm_xyxy_to_qwen1000(cnode.bbox_norm)}, "
                    f"relative_depth={cnode.depth_median}."
                )
                extra_geom_2d_lines.append(
                    f"Candidate [C{c_idx}] '{cnode.label}': bbox={norm_xyxy_to_qwen1000(cnode.bbox_norm)}."
                )

        comp_note = (
            "\nGreen boxes [C1..] mark competing candidate objects for comparison."
            if extra_boxes
            else ""
        )
        extra_geom_block = ("\n" + "\n".join(extra_geom_lines) + "\n") if extra_geom_lines else ""
        extra_geom_2d_block = ("\n" + "\n".join(extra_geom_2d_lines) + "\n") if extra_geom_2d_lines else ""

        is_geom_pred = is_geometric_predicate(claimed)
        effective_alpha = self.config.geometric_crd_alpha if is_geom_pred else self.config.crd_alpha

        if obj_node is not None:
            all_roi_boxes = [subj_node.bbox_norm, obj_node.bbox_norm] + [b for _, b, _ in extra_boxes]
            roi = union_box(all_roi_boxes, pad=self.config.roi_padding)
            labeled = [
                (f"S: {subj_node.label[:18]}", subj_node.bbox_norm, (220, 38, 38)),
                (f"O: {obj_node.label[:18]}", obj_node.bbox_norm, (37, 99, 235)),
            ] + extra_boxes
            expert_img = draw_labeled_boxes_on_crop(image, roi, labeled)
            relation_question = (
                f"In this cropped region, red box [S] is '{subj_node.label}' and blue box [O] is '{obj_node.label}'.{comp_note}\n"
                f"Evaluated {view_desc}, what is the spatial relation of [S] relative to [O]?\n"
                f"{options_block}\n"
                f"Answer with a single uppercase letter ({', '.join(letters)}) only, with no parentheses or extra text:"
            )
            if is_geom_pred:
                # Degraded-2D Amateur: withholds depth & ego orientation to model flat-2D / unflipped shortcuts,
                # paired with scale-calibrated agreement-gated alpha_eff so true agreement is never inverted.
                amateur_geom_2d = (
                    f"Subject [S] '{subj_node.label}': bbox={norm_xyxy_to_qwen1000(subj_node.bbox_norm)}.\n"
                    f"Object [O] '{obj_node.label}': bbox={norm_xyxy_to_qwen1000(obj_node.bbox_norm)}.\n"
                    f"{extra_geom_2d_block}"
                )
                amateur_prompt = (
                    "Without seeing the image, depth, or person orientation, guess the spatial relation "
                    "of [S] relative to [O] from coarse 2D boxes and object names alone:\n"
                    f"{amateur_geom_2d}{options_block}\n"
                    f"Answer with a single uppercase letter ({', '.join(letters)}) only, with no parentheses or extra text:"
                )
            else:
                amateur_geom = (
                    f"Subject [S] '{subj_node.label}': bbox={norm_xyxy_to_qwen1000(subj_node.bbox_norm)}, "
                    f"relative_depth={subj_node.depth_median}.\n"
                    f"Object [O] '{obj_node.label}': bbox={norm_xyxy_to_qwen1000(obj_node.bbox_norm)}, "
                    f"relative_depth={obj_node.depth_median}.\n"
                    f"{extra_geom_block}"
                )
                amateur_prompt = (
                    "Without seeing the image pixels, predict the spatial relation of [S] relative to [O] "
                    f"{view_desc} based ONLY on coarse bounding-box geometry and linguistic priors:\n"
                    f"{amateur_geom}{options_block}\n"
                    f"Answer with a single uppercase letter ({', '.join(letters)}) only, with no parentheses or extra text:"
                )
        else:
            labeled = [(f"S: {subj_node.label[:18]}", subj_node.bbox_norm, (220, 38, 38))] + extra_boxes
            expert_img = draw_labeled_boxes_on_crop(image, [0.0, 0.0, 1.0, 1.0], labeled)
            relation_question = (
                f"Red box [S] highlights '{subj_node.label}'.{comp_note}\n"
                f"Evaluated {view_desc}, which spatial position best describes [S]?\n"
                f"{options_block}\n"
                f"Answer with a single uppercase letter ({', '.join(letters)}) only, with no parentheses or extra text:"
            )
            if is_geom_pred:
                amateur_prompt = (
                    "Without seeing the image or depth, guess the position of [S] from coarse 2D box "
                    f"{norm_xyxy_to_qwen1000(subj_node.bbox_norm)} and object name '{subj_node.label}':\n"
                    f"{extra_geom_2d_block}{options_block}\n"
                    f"Answer with a single uppercase letter ({', '.join(letters)}) only, with no parentheses or extra text:"
                )
            else:
                amateur_prompt = (
                    "Without seeing the image pixels, predict the position of [S] based ONLY on "
                    f"label '{subj_node.label}' and coarse box {norm_xyxy_to_qwen1000(subj_node.bbox_norm)}:\n"
                    f"{extra_geom_block}{options_block}\n"
                    f"Answer with a single uppercase letter ({', '.join(letters)}) only, with no parentheses or extra text:"
                )

        ex_raw = self.vlm.score_option_logits(expert_img, relation_question, letters)
        self.vlm_calls += 1
        use_crd = self.config.enable_gg_crd and effective_alpha > 0.0
        if use_crd:
            am_raw = self.vlm.score_option_logits(None, amateur_prompt, letters)
            self.vlm_calls += 1
        else:
            am_raw = {l: 0.0 for l in letters}

        ex_logits = {letter_to_pred[l]: ex_raw.get(l, 0.0) for l in letters}
        am_logits = {letter_to_pred[l]: am_raw.get(l, 0.0) for l in letters}
        return compute_gg_crd(
            claimed_predicate=claimed,
            expert_logits=ex_logits,
            amateur_logits=am_logits,
            alpha=effective_alpha,
            beta=self.config.crd_beta,
            antonym_predicate=get_antonym(claimed),
            enabled=use_crd,
        )

    def _evaluate_superlative_candidates(
        self,
        claim: VisualDependencyClaim,
        entities: dict[str, list[EntityNode]],
        ref_node: EntityNode | None,
        image_size: tuple[int, int],
        prereq_filters: Sequence[tuple[str, EntityNode | None, str, str | None]] = (),
        delta_z: float = 1.0,
    ) -> tuple[list[dict[str, Any]], float | None, str, str]:
        """Rank candidate entities for closest/farthest/closer/farther/highest/lowest.

        Respects Hop-1 prerequisite spatial filters (e.g., on_left_side, ego right_of) so a
        candidate on the wrong side of the scene cannot steal rank #1 and falsely contradict
        the true multi-hop answer.
        """
        candidates = claim.candidates or []
        ranking: list[dict[str, Any]] = []
        pred = canonicalize_predicate(claim.predicate)
        camera_ref = ref_node is None and (
            is_camera_viewer(claim.obj) or is_camera_viewer(claim.ref_anchor)
        )

        for cand_lbl in candidates:
            nodes = _lookup_nodes(entities, cand_lbl)
            if not nodes:
                continue
            node = _select_primary_node(nodes)
            assert node is not None
            if pred in {"closest_to", "farthest_from", "closer_to", "farther_from"}:
                if ref_node is not None:
                    metric = compute_3d_proxy_distance(
                        node.bbox_norm, node.depth_median, ref_node.bbox_norm, ref_node.depth_median, image_size
                    )
                elif camera_ref and node.depth_median is not None:
                    metric = float(node.depth_median)
                else:
                    continue
            elif pred in {"highest", "lowest"}:
                _, cy = box_center(node.bbox_norm)
                metric = cy  # smaller cy = higher in image
            else:
                continue

            # Check prerequisite Hop-1 spatial filters (if any) on this candidate.
            violates_prereq = False
            for f_pred, f_ref_node, f_view, f_heading in prereq_filters:
                fg = evaluate_spatial_geometry(
                    predicate=f_pred,
                    subj_box=node.bbox_norm,
                    obj_box=f_ref_node.bbox_norm if f_ref_node is not None else None,
                    subj_z=node.depth_median,
                    obj_z=f_ref_node.depth_median if f_ref_node is not None else None,
                    view=f_view,
                    ego_heading=f_heading,
                    image_size=image_size,
                    delta_z=delta_z,
                    tau=self.config.garf_tau,
                )
                if fg.geom_verdict == "CONTRADICTED":
                    violates_prereq = True
                    break

            ranking.append(
                {
                    "label": cand_lbl,
                    "node_id": node.node_id,
                    "bbox_norm": node.bbox_norm,
                    "depth_median": node.depth_median,
                    "metric": round(metric, 5),
                    "passes_prereq": not violates_prereq,
                }
            )

        if len(ranking) < 2:
            return ranking, None, "NEUTRAL", "fewer than 2 localized candidates for superlative ranking"

        # Multi-hop filter: if >= 2 candidates satisfy Hop-1 filters (or >= 1 and includes claimed),
        # restrict superlative comparison to the prerequisite-compliant subset.
        compliant = [r for r in ranking if r["passes_prereq"]]
        active_pool = compliant if len(compliant) >= 2 else ranking

        reverse = pred in {"farthest_from", "farther_from", "lowest"}
        active_pool.sort(key=lambda item: item["metric"], reverse=reverse)
        # Keep compliant candidates first in the returned ranking for transparent diagnostics.
        non_compliant = [r for r in ranking if not r["passes_prereq"]]
        non_compliant.sort(key=lambda item: item["metric"], reverse=reverse)
        ordered_ranking = (
            active_pool + non_compliant if active_pool is compliant else active_pool
        )

        best = active_pool[0]
        second = active_pool[1] if len(active_pool) >= 2 else best
        subj_key = _normalize_label_key(claim.subject)
        subj_entry = next(
            (
                r
                for r in ordered_ranking
                if _normalize_label_key(r["label"]) == subj_key
                or subj_key in _normalize_label_key(r["label"])
                or _normalize_label_key(r["label"]) in subj_key
            ),
            None,
        )
        if subj_entry is None:
            return ordered_ranking, 0.35, "NEUTRAL", f"claimed subject '{claim.subject}' not in localized superlative ranking"

        if active_pool is compliant and not subj_entry["passes_prereq"]:
            return (
                ordered_ranking,
                0.20,
                "CONTRADICTED",
                f"'{claim.subject}' violates prerequisite spatial filter; compliant leader for {pred} is '{best['label']}' ({best['metric']:.3f})",
            )

        gap = abs(best["metric"] - subj_entry["metric"])
        margin_top2 = abs(best["metric"] - second["metric"])
        if best["label"] == subj_entry["label"]:
            score = 0.90 if margin_top2 >= 0.06 else 0.74
            return ordered_ranking, score, "SUPPORTED", f"'{claim.subject}' ranks #1 for {pred} (metric={best['metric']:.3f})"
        # Calibrated margin (0.08) avoids false contradictions from small monocular relative-depth noise.
        if gap >= 0.08:
            score = max(0.08, 0.28 - 0.4 * gap)
            return (
                ordered_ranking,
                round(score, 4),
                "CONTRADICTED",
                f"geometry ranks '{best['label']}' ({best['metric']:.3f}) ahead of '{claim.subject}' ({subj_entry['metric']:.3f}) for {pred}",
            )
        return ordered_ranking, 0.50, "NEUTRAL", f"close tie between '{best['label']}' and '{claim.subject}' for {pred} (gap={gap:.3f})"

    def build_evidence(
        self,
        image: Image.Image,
        question: SpatialQuestion,
        initial: InitialReasoningOutput,
    ) -> tuple[dict[str, list[EntityNode]], list[RelationEvidence]]:
        """Build complete on-demand HSGG visual evidence for every EVPV claim."""
        entities, depth_map = self.build_entities(image, question, initial)
        delta_z = compute_depth_range(depth_map)
        evidences: list[RelationEvidence] = []
        cached_ego_heading: str | None = None
        cached_ego_crd: ContrastiveRelationScore | None = None

        # On-demand BHEP Level-1 -> Level-2 part expansion & bottom-up attribute propagation (capped at 2 parents).
        child_by_parent: dict[str, list[EntityNode]] = {}
        expanded_count = 0
        next_child_idx = sum(len(v) for v in entities.values()) + 1
        for nodes in list(entities.values()):
            for node in nodes:
                if expanded_count >= 2:
                    break
                if self._needs_bhep_expansion(node, initial.claims):
                    children = self._expand_bhep_hierarchy(image, node, depth_map, next_child_idx)
                    if children:
                        child_by_parent[node.node_id] = children
                        next_child_idx += len(children)
                        for ch in children:
                            entities.setdefault(_normalize_label_key(ch.label), []).append(ch)
                    expanded_count += 1
            if expanded_count >= 2:
                break

        # Pre-estimate anchor heading once if this is an Ego-centric question.
        ego_anchors: list[str] = []
        if initial.ego_anchor:
            ego_anchors.append(initial.ego_anchor)
        for c in initial.claims:
            if c.ref_anchor and c.ref_anchor not in ego_anchors:
                ego_anchors.append(c.ref_anchor)
        default_ego_anchor_node: EntityNode | None = None
        if question.view == "ego" and ego_anchors:
            if any(is_camera_viewer(anc) for anc in ego_anchors):
                # Camera-wearer ("I" / "the viewer") shares the camera forward frame directly.
                cached_ego_heading = "away_from_camera"
            else:
                for anc_lbl in ego_anchors:
                    anchor_nodes = _lookup_nodes(entities, anc_lbl)
                    anchor_primary = _select_primary_node(anchor_nodes)
                    if anchor_primary is not None:
                        default_ego_anchor_node = anchor_primary
                        cached_ego_heading, cached_ego_crd = self._estimate_ego_heading(image, anchor_primary)
                        break

        # Collect Hop-1 directional/positional filter claims on the target answer so superlative
        # ranking evaluates ONLY candidates satisfying prerequisite multi-hop constraints.
        prereq_filter_preds = {
            "on_left_side",
            "on_right_side",
            "on_top_side",
            "on_bottom_side",
            "left_of",
            "right_of",
            "above",
            "below",
            "in_front_of",
            "behind",
        }
        prereq_filters: list[tuple[str, EntityNode | None, str, str | None]] = []
        chosen_opt_key = _normalize_label_key(
            question.options.get(initial.answer_letter or "", "")
        )
        for c in initial.claims:
            cp = canonicalize_predicate(c.predicate)
            if cp not in prereq_filter_preds:
                continue
            # Only apply as candidate filter when the claim constrains the target option (or ego anchor).
            c_subj_key = _normalize_label_key(c.subject)
            if chosen_opt_key and c_subj_key != chosen_opt_key and c_subj_key not in chosen_opt_key and chosen_opt_key not in c_subj_key:
                continue
            f_ref = _select_primary_node(_lookup_nodes(entities, c.obj)) if c.obj else None
            if f_ref is None and c.view == "ego":
                f_ref = _select_primary_node(_lookup_nodes(entities, c.ref_anchor)) or default_ego_anchor_node
            f_pred = cp
            if f_ref is None and (is_camera_viewer(c.obj) or is_camera_viewer(c.ref_anchor)):
                f_pred = {
                    "left_of": "on_left_side",
                    "right_of": "on_right_side",
                    "above": "on_top_side",
                    "below": "on_bottom_side",
                }.get(cp, cp)
            prereq_filters.append((f_pred, f_ref, c.view, cached_ego_heading))

        for claim in initial.claims:
            subj_nodes = _lookup_nodes(entities, claim.subject)
            obj_nodes = _lookup_nodes(entities, claim.obj) if claim.claim_type != "attribute" else []
            anchor_nodes = _lookup_nodes(entities, claim.ref_anchor)

            hint_box = (
                initial.pred_bbox_norm
                if initial.answer_letter
                and _normalize_label_key(question.options.get(initial.answer_letter, "")) == _normalize_label_key(claim.subject)
                else None
            )
            subj_node = _select_primary_node(subj_nodes, hint_bbox_norm=hint_box)
            obj_node = _select_primary_node(obj_nodes)
            anchor_node = _select_primary_node(anchor_nodes) or (
                default_ego_anchor_node if claim.view == "ego" else None
            )

            # For ego claims where obj wasn't explicitly set, bind obj to anchor_node.
            if claim.view == "ego" and obj_node is None and anchor_node is not None and claim.predicate != "facing":
                obj_node = anchor_node

            cand_map: dict[str, list[EntityNode]] = {}
            competing_nodes: list[EntityNode] = []
            for cand in claim.candidates:
                c_nodes = _lookup_nodes(entities, cand)
                cand_map[cand] = c_nodes
                if c_nodes:
                    competing_nodes.append(c_nodes[0])

            geometry: PairGeometryEvidence | None = None
            gg_crd: ContrastiveRelationScore | None = None
            attr_support: float | None = None
            superlative_ranking: list[dict[str, Any]] = []
            subgraph_triplets: list[list[str]] = []

            if subj_node is not None:
                for ch in child_by_parent.get(subj_node.node_id, []):
                    subgraph_triplets.append([subj_node.label, "has_part", ch.label])

            if claim.predicate == "facing" and subj_node is not None:
                heading = cached_ego_heading
                crd_res = cached_ego_crd
                if heading is None or crd_res is None:
                    heading, crd_res = self._estimate_ego_heading(image, subj_node)
                    cached_ego_heading, cached_ego_crd = heading, crd_res
                claimed_dir = canonicalize_predicate(claim.obj) if claim.obj else heading
                if claimed_dir not in crd_res.contrastive_probs:
                    # Free-form facing phrase could not map cleanly -> assign neutral support instead of 0.0
                    claimed_prob = 0.5
                    am_prob = 0.5
                else:
                    claimed_prob = crd_res.contrastive_probs.get(claimed_dir, 0.0)
                    am_prob = crd_res.amateur_probs.get(claimed_dir, 0.0)
                # Re-score claimed direction against cached heading probabilities.
                gg_crd = ContrastiveRelationScore(
                    claimed_predicate=claimed_dir,
                    candidate_predicates=crd_res.candidate_predicates,
                    expert_probs=crd_res.expert_probs,
                    amateur_probs=crd_res.amateur_probs,
                    contrastive_probs=crd_res.contrastive_probs,
                    best_predicate=crd_res.best_predicate,
                    claimed_prob=claimed_prob,
                    best_prob=crd_res.best_prob,
                    amateur_claimed_prob=am_prob,
                    hallucination_gap=round(am_prob - claimed_prob, 5),
                    enabled=crd_res.enabled,
                )
                subgraph_triplets.append([subj_node.label, "facing", heading])

            elif claim.claim_type == "attribute" and subj_node is not None and claim.obj:
                attr_support = self._query_bottom_up_attribute(image, subj_node, claim.obj)
                subgraph_triplets.append([subj_node.label, "has_attribute", claim.obj])

            elif subj_node is not None:
                if self.config.enable_garf:
                    geom_pred = claim.predicate
                    if obj_node is None and (
                        is_camera_viewer(claim.obj)
                        or (claim.view == "ego" and is_camera_viewer(claim.ref_anchor))
                    ):
                        geom_pred = {
                            "left_of": "on_left_side",
                            "right_of": "on_right_side",
                            "above": "on_top_side",
                            "below": "on_bottom_side",
                        }.get(claim.predicate, claim.predicate)
                    geometry = evaluate_spatial_geometry(
                        predicate=geom_pred,
                        subj_box=subj_node.bbox_norm,
                        obj_box=obj_node.bbox_norm if obj_node is not None else None,
                        subj_z=subj_node.depth_median,
                        obj_z=obj_node.depth_median if obj_node is not None else None,
                        view=claim.view,
                        ego_heading=cached_ego_heading,
                        image_size=image.size,
                        delta_z=delta_z,
                        tau=self.config.garf_tau,
                    )

                if claim.predicate in {"closest_to", "farthest_from", "closer_to", "farther_from", "highest", "lowest"}:
                    ref_for_rank = obj_node or anchor_node
                    superlative_ranking, sup_score, sup_verdict, sup_reason = self._evaluate_superlative_candidates(
                        claim,
                        entities,
                        ref_for_rank,
                        image.size,
                        prereq_filters=prereq_filters,
                        delta_z=delta_z,
                    )
                    if geometry is not None and sup_score is not None:
                        geometry.geom_score = sup_score
                        geometry.geom_verdict = sup_verdict
                        geometry.geom_reason = sup_reason

                gg_crd = self._run_gg_crd_for_claim(
                    image=image,
                    claim=claim,
                    subj_node=subj_node,
                    obj_node=obj_node,
                    ego_heading=cached_ego_heading,
                    competing_nodes=competing_nodes,
                )
                subgraph_triplets.append(
                    [
                        subj_node.label,
                        gg_crd.best_predicate,
                        obj_node.label if obj_node is not None else "image",
                    ]
                )

            evidences.append(
                RelationEvidence(
                    claim_id=claim.claim_id,
                    subject_nodes=subj_nodes,
                    object_nodes=obj_nodes,
                    anchor_node=anchor_node,
                    candidate_nodes=cand_map,
                    geometry=geometry,
                    gg_crd=gg_crd,
                    attribute_support=attr_support,
                    superlative_ranking=superlative_ranking,
                    scene_subgraph_triplets=subgraph_triplets,
                )
            )
        return entities, evidences
