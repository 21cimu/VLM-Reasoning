"""Stage 1: Frozen VLM reasoning prompt, EVPV visual dependency checklist parsing & fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from .geometry import qwen1000_to_norm_xyxy
from .schemas import (
    InitialReasoningOutput,
    ReasoningStep,
    SpatialQuestion,
    VisualDependencyClaim,
)


PREDICATE_SYNONYMS: dict[str, str] = {
    "left": "left_of",
    "left of": "left_of",
    "to the left of": "left_of",
    "to his left": "left_of",
    "to her left": "left_of",
    "to their left": "left_of",
    "on the left of": "left_of",
    "left_of": "left_of",
    "right": "right_of",
    "right of": "right_of",
    "to the right of": "right_of",
    "to his right": "right_of",
    "to her right": "right_of",
    "to their right": "right_of",
    "on the right of": "right_of",
    "right_of": "right_of",
    "on the left side": "on_left_side",
    "on the left side of the image": "on_left_side",
    "left side": "on_left_side",
    "on_left_side": "on_left_side",
    "on the right side": "on_right_side",
    "on the right side of the image": "on_right_side",
    "right side": "on_right_side",
    "on_right_side": "on_right_side",
    "in front": "in_front_of",
    "in front of": "in_front_of",
    "in_front_of": "in_front_of",
    "ahead of": "in_front_of",
    "behind": "behind",
    "in back of": "behind",
    "above": "above",
    "over": "above",
    "on top of": "above",
    "higher": "higher_than",
    "higher than": "higher_than",
    "higher_than": "higher_than",
    "highest": "highest",
    "below": "below",
    "under": "below",
    "underneath": "below",
    "beneath": "below",
    "lower": "lower_than",
    "lower than": "lower_than",
    "lower_than": "lower_than",
    "lowest": "lowest",
    "closest": "closest_to",
    "closest to": "closest_to",
    "nearest": "closest_to",
    "nearest to": "closest_to",
    "closest_to": "closest_to",
    "closer": "closer_to",
    "closer to": "closer_to",
    "closer_to": "closer_to",
    "farthest": "farthest_from",
    "farthest from": "farthest_from",
    "furthest": "farthest_from",
    "furthest from": "farthest_from",
    "farthest_from": "farthest_from",
    "farther": "farther_from",
    "farther from": "farther_from",
    "further": "farther_from",
    "further from": "farther_from",
    "farther_from": "farther_from",
    "on": "on",
    "holding": "holding",
    "wearing": "wearing",
    "next to": "next_to",
    "next_to": "next_to",
    "beside": "next_to",
    "near": "near",
    "inside": "inside",
    "in": "inside",
    "touching": "touching",
    "attribute": "has_attribute",
    "has_attribute": "has_attribute",
    "facing": "facing",
    "orientation": "facing",
    "toward_camera": "toward_camera",
    "toward camera": "toward_camera",
    "toward the camera": "toward_camera",
    "towards camera": "toward_camera",
    "towards the camera": "toward_camera",
    "facing camera": "toward_camera",
    "facing the camera": "toward_camera",
    "facing toward the camera": "toward_camera",
    "facing towards the camera": "toward_camera",
    "facing forward": "toward_camera",
    "away_from_camera": "away_from_camera",
    "away from camera": "away_from_camera",
    "away from the camera": "away_from_camera",
    "facing away": "away_from_camera",
    "facing away from camera": "away_from_camera",
    "facing away from the camera": "away_from_camera",
    "back to camera": "away_from_camera",
    "facing_left": "facing_left",
    "facing left": "facing_left",
    "facing toward the left": "facing_left",
    "facing toward the left side of the image": "facing_left",
    "facing_right": "facing_right",
    "facing right": "facing_right",
    "facing toward the right": "facing_right",
    "facing toward the right side of the image": "facing_right",
}

GEOMETRIC_PREDICATES: frozenset[str] = frozenset(
    {
        "left_of",
        "right_of",
        "on_left_side",
        "on_right_side",
        "on_top_side",
        "on_bottom_side",
        "above",
        "below",
        "higher_than",
        "lower_than",
        "highest",
        "lowest",
        "closest_to",
        "farthest_from",
        "closer_to",
        "farther_from",
    }
)

INTERACTION_PREDICATES: frozenset[str] = frozenset(
    {
        "on",
        "holding",
        "wearing",
        "touching",
        "inside",
        "next_to",
        "near",
        "in_front_of",
        "behind",
    }
)

PREDICATE_ANTONYMS: dict[str, str] = {
    "left_of": "right_of",
    "right_of": "left_of",
    "on_left_side": "on_right_side",
    "on_right_side": "on_left_side",
    "in_front_of": "behind",
    "behind": "in_front_of",
    "above": "below",
    "below": "above",
    "higher_than": "lower_than",
    "lower_than": "higher_than",
    "highest": "lowest",
    "lowest": "highest",
    "closest_to": "farthest_from",
    "farthest_from": "closest_to",
    "closer_to": "farther_from",
    "farther_from": "closer_to",
}

PREDICATE_CONTRAST_SETS: dict[str, list[str]] = {
    "left_of": ["left_of", "right_of", "aligned_horizontally"],
    "right_of": ["left_of", "right_of", "aligned_horizontally"],
    "on_left_side": ["on_left_side", "on_right_side", "center"],
    "on_right_side": ["on_left_side", "on_right_side", "center"],
    "in_front_of": ["in_front_of", "behind", "same_depth"],
    "behind": ["in_front_of", "behind", "same_depth"],
    "above": ["above", "below", "same_height"],
    "below": ["above", "below", "same_height"],
    "higher_than": ["higher_than", "lower_than", "same_height"],
    "lower_than": ["higher_than", "lower_than", "same_height"],
    "highest": ["highest", "lowest", "middle_height"],
    "lowest": ["highest", "lowest", "middle_height"],
    "closest_to": ["closest_to", "farthest_from", "intermediate_distance"],
    "farthest_from": ["closest_to", "farthest_from", "intermediate_distance"],
    "closer_to": ["closer_to", "farther_from", "same_distance"],
    "farther_from": ["closer_to", "farther_from", "same_distance"],
    "on": ["on", "next_to", "under", "not_related"],
    "holding": ["holding", "next_to", "wearing", "not_related"],
    "wearing": ["wearing", "holding", "next_to", "not_related"],
    "next_to": ["next_to", "on", "far_from", "not_related"],
    "near": ["near", "far_from", "not_related"],
    "inside": ["inside", "outside", "on", "not_related"],
    "touching": ["touching", "separated", "overlapping_not_touching"],
    "facing": ["toward_camera", "away_from_camera", "facing_left", "facing_right"],
}

PREDICATE_DESCRIPTIONS: dict[str, str] = {
    "left_of": "to the left of",
    "right_of": "to the right of",
    "aligned_horizontally": "horizontally aligned with (neither clearly left nor right)",
    "on_left_side": "on the left side of the image",
    "on_right_side": "on the right side of the image",
    "center": "near the horizontal center of the image",
    "in_front_of": "in front of",
    "behind": "behind",
    "same_depth": "at roughly the same depth as",
    "above": "above",
    "below": "below",
    "same_height": "at roughly the same vertical height as",
    "higher_than": "higher than",
    "lower_than": "lower than",
    "highest": "the highest among the candidates",
    "lowest": "the lowest among the candidates",
    "middle_height": "neither the highest nor the lowest",
    "closest_to": "the closest to",
    "farthest_from": "the farthest from",
    "intermediate_distance": "neither the closest nor the farthest",
    "closer_to": "closer to",
    "farther_from": "farther from",
    "same_distance": "at roughly the same distance from",
    "on": "resting on top of",
    "under": "underneath",
    "holding": "holding",
    "wearing": "wearing",
    "next_to": "next to",
    "near": "near",
    "far_from": "far from",
    "inside": "inside",
    "outside": "outside of",
    "touching": "physically touching",
    "separated": "physically separated from",
    "overlapping_not_touching": "visually overlapping in 2D but not physically touching",
    "not_related": "not directly interacting with",
    "toward_camera": "facing toward the camera",
    "away_from_camera": "facing away from the camera",
    "facing_left": "facing toward the left side of the image",
    "facing_right": "facing toward the right side of the image",
}


def canonicalize_predicate(raw: str | None) -> str:
    """Normalize a free-form spatial predicate into a canonical token."""
    if not raw:
        return "related_to"
    cleaned = re.sub(r"[^a-z0-9_\s]+", " ", raw.strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned in PREDICATE_SYNONYMS:
        return PREDICATE_SYNONYMS[cleaned]
    underscored = cleaned.replace(" ", "_")
    if underscored in PREDICATE_SYNONYMS:
        return PREDICATE_SYNONYMS[underscored]
    for key, canon in PREDICATE_SYNONYMS.items():
        if key in cleaned and len(key) >= 4:
            return canon
    return underscored or "related_to"


def get_antonym(predicate: str) -> str | None:
    return PREDICATE_ANTONYMS.get(canonicalize_predicate(predicate))


def get_contrast_predicates(predicate: str) -> list[str]:
    canon = canonicalize_predicate(predicate)
    if canon in PREDICATE_CONTRAST_SETS:
        return list(PREDICATE_CONTRAST_SETS[canon])
    ant = PREDICATE_ANTONYMS.get(canon)
    if ant:
        return [canon, ant, "not_related"]
    return [canon, "not_related"]


CAMERA_VIEWER_ALIASES: frozenset[str] = frozenset(
    {
        "i",
        "me",
        "my",
        "myself",
        "viewer",
        "the viewer",
        "camera",
        "the camera",
        "observer",
        "the observer",
    }
)


def is_camera_viewer(label: str | None) -> bool:
    """Return True when a phrase refers to the camera/viewer itself rather than a scene object."""
    if not label:
        return False
    norm = re.sub(r"\s+", " ", label.strip().lower()).rstrip(".,;:")
    return norm in CAMERA_VIEWER_ALIASES


def is_geometric_predicate(predicate: str) -> bool:
    return canonicalize_predicate(predicate) in GEOMETRIC_PREDICATES


def build_natural_initial_prompt(question: SpatialQuestion) -> str:
    """Step 1a (decoupled): natural concise spatial reasoning + official Answer/BBox format."""
    options_str = ", ".join(f"({k}) {v}" for k, v in sorted(question.options.items()))
    return (
        f"{question.stem} <choice>{options_str}</choice>\n\n"
        "Think concisely step by step (3-5 short sentences) about the relevant objects, "
        "perspective (if from a person's viewpoint), and spatial relations in the image. "
        "Then provide your final answer and the bounding box of the exact object corresponding "
        "to your answer in [0, 1000] integer coordinates.\n\n"
        "Please end your response with these exact two lines:\n"
        "Answer: (x) option text\n"
        "Bounding Box: [x1, y1, x2, y2]\n"
    )


def build_checklist_extraction_prompt(
    question: SpatialQuestion,
    initial_cot_text: str,
    answer_text: str | None,
) -> str:
    """Step 1b (decoupled, text-only): extract explicit EVPV dependencies & ego anchor cleanly."""
    return (
        "You are extracting an explicit visual premise checklist from a spatial reasoning question and draft answer.\n"
        "Do NOT solve the question yourself; faithfully decompose the required spatial constraints "
        "and the draft reasoning's visual claims into verifiable atomic premises.\n\n"
        f"Question (choices omitted): {question.stem}\n"
        f"Expected viewpoint: {question.view}\n"
        f"Draft reasoning:\n{initial_cot_text.strip()}\n"
        f"Draft chosen object: {answer_text or 'unknown'}\n\n"
        "Return ONLY a single valid JSON object matching this schema:\n"
        "{\n"
        '  "view": "exo | ego",\n'
        '  "ego_anchor": "exact phrase of the reference person/object whose perspective is used, or null",\n'
        '  "reasoning_steps": [\n'
        "    {\n"
        '      "step_text": "One atomic claim from the draft reasoning",\n'
        '      "visual_dependency": {\n'
        '        "type": "attribute | position | relation | perspective",\n'
        '        "subject": "object phrase",\n'
        '        "predicate": "left_of | right_of | in_front_of | behind | closest_to | farthest_from | closer_to | farther_from | on_left_side | on_right_side | highest | lowest | above | below | on | holding | wearing | facing | has_attribute",\n'
        '        "object": "reference object phrase or facing direction (toward_camera/away_from_camera/facing_left/facing_right) or attribute value or null",\n'
        '        "view": "exo | ego",\n'
        '        "ref_anchor": "ego_anchor phrase or null"\n'
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- If the question is from a person/object's perspective, ALWAYS fill ego_anchor and include a 'facing' claim for ego_anchor.\n"
        "- Always resolve pronouns ('him', 'her', 'his', 'their') to the concrete ego_anchor phrase.\n"
        "- For claims about the chosen object, use the exact concrete phrase from Draft chosen object (never generic placeholders like 'the object' or 'white object').\n"
        "- Keep 1 to 4 concise verifiable claims; set visual_dependency to null for pure logic steps.\n"
    )


def build_initial_checklist_prompt(question: SpatialQuestion) -> str:
    """Build the Stage-1 EVPV prompt eliciting steps + visual_dependency checklist + answer/bbox."""
    options_str = ", ".join(f"({k}) {v}" for k, v in sorted(question.options.items()))
    view_hint = (
        "Note: This question asks from a specific person/object's ego-centric perspective. "
        "Explicitly declare the reference anchor's facing orientation as a step."
        if question.view == "ego"
        else "Use the camera/image perspective unless the question states otherwise."
    )
    return (
        "You are an expert in multi-hop spatial reasoning and object grounding.\n"
        "Solve the question step by step and declare the explicit visual dependency of each step "
        "so every spatial relation can be independently verified.\n"
        f"{view_hint}\n\n"
        f"Question: {question.stem}\n"
        f"Choices: {options_str}\n\n"
        "Respond ONLY with a single valid JSON object matching this exact schema:\n"
        "{\n"
        '  "reasoning_steps": [\n'
        "    {\n"
        '      "step_text": "Concise single reasoning step",\n'
        '      "visual_dependency": {\n'
        '        "type": "attribute | position | relation | perspective",\n'
        '        "subject": "object phrase",\n'
        '        "predicate": "canonical spatial/attribute predicate (e.g., left_of, right_of, in_front_of, behind, closest_to, farthest_from, on_left_side, on_right_side, highest, lowest, above, below, on, facing, has_attribute)",\n'
        '        "object": "reference object phrase or attribute value or null",\n'
        '        "view": "exo | ego",\n'
        '        "ref_anchor": "perspective reference person/object or null"\n'
        "      }\n"
        "    }\n"
        "  ],\n"
        '  "answer": "(x) option text",\n'
        '  "bounding_box": [x1, y1, x2, y2]\n'
        "}\n"
        "Rules:\n"
        "- Set visual_dependency to null ONLY for purely logical conclusion steps.\n"
        "- bounding_box must be the target answer object in [0, 1000] integer coordinates [x1, y1, x2, y2].\n"
        "- If multiple instances match the option text, ground the exact instance satisfying all spatial relations.\n"
    )


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from raw VLM output (fenced or unfenced)."""
    if not raw_text:
        return None
    stripped = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(stripped)

    # Also find the outermost balanced {...} block if extra prose surrounds JSON.
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for text in candidates:
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Handle trailing commas lightly.
            cleaned = re.sub(r",\s*([}\]])", r"\1", text)
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def parse_answer_from_text(
    raw_text: str, options: dict[str, str]
) -> tuple[str | None, str | None]:
    """Extract (letter, '(x) option text') preferring the LAST explicit Answer/option mention."""
    if not raw_text:
        return None, None
    # Prefer the LAST explicit "Answer: (x)" marker (safe for multi-paragraph CoT).
    explicit = re.findall(r"Answer\s*:\s*\(?([a-dA-D])\)?", raw_text, flags=re.IGNORECASE)
    if explicit:
        letter: str | None = explicit[-1].lower()
    else:
        parens = re.findall(r"\(([a-dA-D])\)", raw_text)
        if parens:
            letter = parens[-1].lower()
        else:
            stripped = raw_text.strip().lower()
            if stripped in {"a", "b", "c", "d"}:
                letter = stripped
            else:
                lowered = raw_text.lower()
                letter = None
                for k, v in options.items():
                    if v and v.lower() in lowered:
                        letter = k
                        break
                if letter is None:
                    return None, None

    opt_text = options.get(letter, "")
    formatted = f"({letter}) {opt_text}".strip() if opt_text else f"({letter})"
    return letter, formatted


def parse_bbox_from_text(raw_text: str) -> list[float] | None:
    """Extract [x1, y1, x2, y2] preferring the LAST 'Bounding Box: [...]' or bracketed 4-tuple."""
    if not raw_text:
        return None
    explicit = list(
        re.finditer(
            r"Bounding\s*Box\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
            raw_text,
            flags=re.IGNORECASE,
        )
    )
    matches = explicit or list(
        re.finditer(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
            raw_text,
        )
    )
    if not matches:
        return None
    m = matches[-1]
    return qwen1000_to_norm_xyxy([float(m.group(i)) for i in range(1, 5)])


def _infer_ref_anchor_from_question(question: SpatialQuestion) -> str | None:
    ego_patterns = (
        r"from the perspective of (?:the )?([^,?\.]+)",
        r"from (?:the )?([^,?\.]+?)'s (?:perspective|point of view|viewpoint|position)",
        r"according to (?:the )?([^,?\.]+?)(?:,|\?|$|\s+which\b|\s+what\b|\s+who\b)",
        r"standing in (?:the )?([^,?\.]+?)'s (?:shoes|position|place)",
        r"if you were (?:the )?([^,?\.]+?)(?:,|\?|$)",
        r"to (?:the )?([a-z0-9\s\-]+?)'s (?:left|right|front|back)",
    )
    for pat in ego_patterns:
        m = re.search(pat, question.stem, flags=re.IGNORECASE)
        if m:
            cand = m.group(1).strip().rstrip(".,;")
            if cand and cand.lower() not in {"image", "camera", "viewer", "the image", "the camera"}:
                return cand
    m_ref = re.search(
        r"(?:closest to|farthest from|furthest from|left of|right of|in front of|behind|near|next to|on)\s+(?:the )?([a-z0-9\s\-]+?)(?:\?|$|,|\s+is\b)",
        question.stem,
        flags=re.IGNORECASE,
    )
    if m_ref:
        cand = m_ref.group(1).strip()
        if cand.lower() not in {"him", "her", "them", "it", "the image", "image"}:
            return cand
    return None


def extract_fallback_claims(
    question: SpatialQuestion, answer_letter: str | None
) -> list[VisualDependencyClaim]:
    """Deterministic fallback extractor when VLM omits EVPV visual_dependency claims."""
    claims: list[VisualDependencyClaim] = []
    subject = question.options.get(answer_letter or "", "")
    if not subject and question.options:
        subject = next(iter(question.options.values()))
    if not subject:
        return claims

    stem_lower = question.stem.lower()
    ref_anchor = _infer_ref_anchor_from_question(question)
    all_candidates = list(question.options.values())

    # 1. Perspective anchor facing claim for ego-centric queries.
    if question.view == "ego" and ref_anchor:
        claims.append(
            VisualDependencyClaim(
                claim_id=f"fb_{len(claims)+1}",
                step_index=len(claims) + 1,
                claim_type="perspective",
                subject=ref_anchor,
                predicate="facing",
                obj=None,
                view="ego",
                ref_anchor=ref_anchor,
                raw_text=f"Determine facing direction of {ref_anchor}",
                source="fallback_extractor",
            )
        )

    # 2. Extract tagged or keyword-matched spatial predicates from question_tag / stem.
    patterns: list[tuple[str, str, str]] = [
        (r"\bon the left side\b", "position", "on_left_side"),
        (r"\bon the right side\b", "position", "on_right_side"),
        (r"\bto (?:the |his |her |their )?left\b|\bleft of\b", "position", "left_of"),
        (r"\bto (?:the |his |her |their )?right\b|\bright of\b", "position", "right_of"),
        (r"\bin front of\b", "position", "in_front_of"),
        (r"\bbehind\b", "position", "behind"),
        (r"\bclosest\b|\bnearest\b", "relation", "closest_to"),
        (r"\bfarthest\b|\bfurthest\b", "relation", "farthest_from"),
        (r"\bhighest\b", "relation", "highest"),
        (r"\blowest\b", "relation", "lowest"),
        (r"\babove\b", "position", "above"),
        (r"\bbelow\b|\bunder\b", "position", "below"),
    ]
    seen_preds: set[str] = set()
    for regex, ctype, pred in patterns:
        if re.search(regex, stem_lower) and pred not in seen_preds:
            seen_preds.add(pred)
            obj_val: str | None = None
            if pred not in {"on_left_side", "on_right_side", "highest", "lowest"}:
                obj_val = ref_anchor
            claims.append(
                VisualDependencyClaim(
                    claim_id=f"fb_{len(claims)+1}",
                    step_index=len(claims) + 1,
                    claim_type=ctype,
                    subject=subject,
                    predicate=pred,
                    obj=obj_val,
                    view=question.view,
                    ref_anchor=ref_anchor if question.view == "ego" else None,
                    candidates=all_candidates if pred in {"closest_to", "farthest_from", "highest", "lowest"} else [],
                    raw_text=f"{subject} {pred} {obj_val or ''}".strip(),
                    source="fallback_extractor",
                )
            )

    # 3. Attribute constraint from <ATT>...</ATT> tag if present.
    for att_text in re.findall(r"<ATT>(.*?)</ATT>", question.question_tag, flags=re.IGNORECASE):
        att_clean = att_text.strip()
        if att_clean:
            claims.append(
                VisualDependencyClaim(
                    claim_id=f"fb_{len(claims)+1}",
                    step_index=len(claims) + 1,
                    claim_type="attribute",
                    subject=subject,
                    predicate="has_attribute",
                    obj=att_clean,
                    view=question.view,
                    raw_text=f"{subject} matches attribute '{att_clean}'",
                    source="fallback_extractor",
                )
            )
    return claims


def parse_decoupled_stage1(
    natural_raw: str,
    checklist_raw: str,
    question: SpatialQuestion,
) -> InitialReasoningOutput:
    """Parse Step 1a (natural CoT + Answer/BBox) + Step 1b (pure-text EVPV checklist JSON)."""
    answer_letter, answer_text = parse_answer_from_text(natural_raw, question.options)
    pred_bbox_norm = parse_bbox_from_text(natural_raw)
    # Also tolerate JSON output if a mock or model replied in JSON during Step 1a.
    if answer_letter is None or pred_bbox_norm is None:
        nat_json = extract_json_object(natural_raw)
        if nat_json is not None:
            if answer_letter is None and isinstance(nat_json.get("answer"), str):
                answer_letter, answer_text = parse_answer_from_text(nat_json["answer"], question.options)
            raw_box = nat_json.get("bounding_box") or nat_json.get("bbox")
            if pred_bbox_norm is None and isinstance(raw_box, list) and len(raw_box) == 4:
                try:
                    pred_bbox_norm = qwen1000_to_norm_xyxy([float(v) for v in raw_box])
                except (TypeError, ValueError):
                    pass

    payload = extract_json_object(checklist_raw)
    steps: list[ReasoningStep] = []
    claims: list[VisualDependencyClaim] = []
    default_anchor = _infer_ref_anchor_from_question(question)
    ego_anchor = default_anchor

    if payload is not None:
        raw_ego = payload.get("ego_anchor") or payload.get("ref_anchor")
        if isinstance(raw_ego, str) and raw_ego.strip() and raw_ego.strip().lower() != "null":
            ego_anchor = raw_ego.strip()
        raw_steps = (
            payload.get("reasoning_steps")
            or payload.get("steps")
            or payload.get("claims")
            or []
        )
        if isinstance(raw_steps, list):
            for idx, item in enumerate(raw_steps, start=1):
                if not isinstance(item, dict):
                    continue
                step_text = str(item.get("step_text") or item.get("text") or "").strip()
                raw_dep = item.get("visual_dependency")
                if raw_dep is None and "predicate" in item:
                    raw_dep = item
                claim = _parse_dependency_item(
                    raw_dep=raw_dep,
                    step_index=idx,
                    claim_idx=len(claims) + 1,
                    question=question,
                    default_anchor=ego_anchor,
                )
                if claim is not None:
                    claims.append(claim)
                steps.append(ReasoningStep(step_index=idx, step_text=step_text, visual_dependency=claim))

    # Ensure Ego questions always carry the resolved ego_anchor and at least a fallback checklist if empty.
    if not claims:
        claims = extract_fallback_claims(question, answer_letter)
    if question.view == "ego" and ego_anchor:
        for c in claims:
            if c.view == "ego" and not c.ref_anchor:
                c.ref_anchor = ego_anchor

    return InitialReasoningOutput(
        steps=steps,
        claims=claims,
        answer_letter=answer_letter,
        answer_text=answer_text,
        pred_bbox_norm=pred_bbox_norm,
        ego_anchor=ego_anchor if question.view == "ego" else None,
        raw_response=natural_raw,
        checklist_raw_response=checklist_raw,
        parse_ok=(answer_letter is not None),
    )


def parse_initial_reasoning(
    raw_text: str, question: SpatialQuestion
) -> InitialReasoningOutput:
    """Parse Stage-1 VLM JSON (or fallback text) into structured steps, claims, answer, bbox."""
    payload = extract_json_object(raw_text)
    steps: list[ReasoningStep] = []
    claims: list[VisualDependencyClaim] = []
    answer_letter: str | None = None
    answer_text: str | None = None
    pred_bbox_norm: list[float] | None = None
    parse_ok = payload is not None
    default_anchor = _infer_ref_anchor_from_question(question)

    if payload is not None:
        raw_ans = payload.get("answer") or payload.get("final_answer") or payload.get("finalanswer")
        if isinstance(raw_ans, str):
            answer_letter, answer_text = parse_answer_from_text(raw_ans, question.options)

        raw_box = payload.get("bounding_box") or payload.get("bbox") or payload.get("pred_bbox")
        if isinstance(raw_box, list) and len(raw_box) == 4:
            try:
                pred_bbox_norm = qwen1000_to_norm_xyxy([float(v) for v in raw_box])
            except (TypeError, ValueError):
                pred_bbox_norm = None

        raw_steps = (
            payload.get("reasoning_steps")
            or payload.get("reasoningprocess")
            or payload.get("steps")
            or []
        )
        if isinstance(raw_steps, list):
            for idx, item in enumerate(raw_steps, start=1):
                if not isinstance(item, dict):
                    continue
                step_text = str(
                    item.get("step_text") or item.get("steptext") or item.get("text") or ""
                ).strip()
                raw_dep = item.get("visual_dependency")
                if raw_dep is None:
                    raw_dep = item.get("visualdependency")
                claim = _parse_dependency_item(
                    raw_dep=raw_dep,
                    step_index=idx,
                    claim_idx=len(claims) + 1,
                    question=question,
                    default_anchor=default_anchor,
                )
                if claim is not None:
                    claims.append(claim)
                steps.append(ReasoningStep(step_index=idx, step_text=step_text, visual_dependency=claim))

    # Fallback extraction for answer & bbox if JSON omitted or failed.
    if answer_letter is None:
        answer_letter, answer_text = parse_answer_from_text(raw_text, question.options)
    if pred_bbox_norm is None:
        pred_bbox_norm = parse_bbox_from_text(raw_text)

    # EVPV omission safeguard: always ensure verifiable spatial claims exist.
    if not claims:
        claims = extract_fallback_claims(question, answer_letter)

    return InitialReasoningOutput(
        steps=steps,
        claims=claims,
        answer_letter=answer_letter,
        answer_text=answer_text,
        pred_bbox_norm=pred_bbox_norm,
        ego_anchor=default_anchor if question.view == "ego" else None,
        raw_response=raw_text,
        parse_ok=parse_ok and (answer_letter is not None),
    )


def _parse_dependency_item(
    raw_dep: Any,
    step_index: int,
    claim_idx: int,
    question: SpatialQuestion,
    default_anchor: str | None,
) -> VisualDependencyClaim | None:
    if raw_dep is None or raw_dep == "" or raw_dep == "null":
        return None
    if isinstance(raw_dep, str):
        # Lightweight string fallback if VLM writes a plain assertion like EVPV original.
        pred = canonicalize_predicate(raw_dep)
        return VisualDependencyClaim(
            claim_id=f"c{claim_idx}",
            step_index=step_index,
            claim_type="relation",
            subject=raw_dep.strip(),
            predicate=pred,
            obj=None,
            view=question.view,
            ref_anchor=default_anchor if question.view == "ego" else None,
            raw_text=raw_dep.strip(),
            source="policy",
        )
    if not isinstance(raw_dep, dict):
        return None

    subject = str(raw_dep.get("subject") or "").strip()
    predicate = canonicalize_predicate(str(raw_dep.get("predicate") or ""))
    if not subject and not predicate:
        return None
    raw_obj = raw_dep.get("object")
    obj = str(raw_obj).strip() if raw_obj not in (None, "", "null") else None
    raw_anchor = raw_dep.get("ref_anchor")
    ref_anchor = str(raw_anchor).strip() if raw_anchor not in (None, "", "null") else (
        default_anchor if question.view == "ego" else None
    )
    # Resolve pronoun references ("him", "her", "them") to explicit ego anchor.
    if obj and obj.lower() in {"him", "her", "them", "the person", "anchor"} and ref_anchor:
        obj = ref_anchor

    # Semantic bug fix: "on_left_side" / "on_right_side" paired with a concrete reference object
    # expresses a binary relative direction (left_of / right_of), not unary image-side position.
    if obj and obj.lower() not in {"image", "the image", "frame", "screen"}:
        if predicate == "on_left_side":
            predicate = "left_of"
        elif predicate == "on_right_side":
            predicate = "right_of"

    ctype = str(raw_dep.get("type") or "relation").strip().lower()
    if ctype not in {"attribute", "position", "relation", "perspective"}:
        ctype = "relation"
    view = str(raw_dep.get("view") or question.view).strip().lower()
    if view not in {"exo", "ego"}:
        view = question.view

    cands = raw_dep.get("candidates")
    if isinstance(cands, list) and cands:
        candidates = [str(c).strip() for c in cands if str(c).strip()]
    elif predicate in {"closest_to", "farthest_from", "closer_to", "farther_from", "highest", "lowest"}:
        candidates = list(question.options.values())
    else:
        candidates = []

    raw_text = str(raw_dep.get("raw_text") or f"{subject} {predicate} {obj or ''}").strip()
    return VisualDependencyClaim(
        claim_id=f"c{claim_idx}",
        step_index=step_index,
        claim_type=ctype,
        subject=subject,
        predicate=predicate,
        obj=obj,
        view=view,
        ref_anchor=ref_anchor,
        candidates=candidates,
        raw_text=raw_text,
        source="policy",
    )
