"""End-to-end tests for HSGG + EVPV v2: decoupled S1, predicate-aware CRD, neutral reobs, Step 5b reground."""

from __future__ import annotations

import json
from typing import Sequence

from PIL import Image

from hsgg_evpv.backends import MockDepthBackend, MockVLMBackend
from hsgg_evpv.metrics import export_scenealign_subgraphs, summarize_traces
from hsgg_evpv.pipeline import HSGGEVPVPipeline, make_ablation_config
from hsgg_evpv.schemas import SpatialQuestion


def _blank_image(size: tuple[int, int] = (640, 480)) -> Image.Image:
    return Image.new("RGB", size, color=(230, 230, 230))


def test_e2e_no_conflict_early_exit_prevents_regression() -> None:
    q = SpatialQuestion.from_row(
        {
            "id": 1,
            "image_path": "ok.jpg",
            "view": "exo",
            "hop": "2hop",
            "question": (
                "Which object on the left side of the image is closest to the lamp? "
                "<choice>(a) mug, (b) book, (c) phone, (d) clock</choice>"
            ),
            "answer": "(a) mug",
            "bbox": [64.0, 192.0, 96.0, 96.0],  # norm [0.10, 0.40, 0.25, 0.60]
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "exo",
                    "ego_anchor": None,
                    "reasoning_steps": [
                        {
                            "step_text": "The mug is on the left side of the image.",
                            "visual_dependency": {
                                "type": "position",
                                "subject": "mug",
                                "predicate": "on_left_side",
                                "object": None,
                                "view": "exo",
                            },
                        },
                        {
                            "step_text": "The mug is closest to the lamp.",
                            "visual_dependency": {
                                "type": "relation",
                                "subject": "mug",
                                "predicate": "closest_to",
                                "object": "lamp",
                                "view": "exo",
                            },
                        },
                    ],
                }
            )
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "entities": [
                        {"label": "mug", "instances": [{"bbox": [100, 400, 250, 600], "confidence": 0.95}]},
                        {"label": "lamp", "instances": [{"bbox": [260, 350, 380, 650], "confidence": 0.95}]},
                        {"label": "book", "instances": [{"bbox": [500, 400, 650, 600], "confidence": 0.90}]},
                        {"label": "phone", "instances": [{"bbox": [700, 420, 820, 560], "confidence": 0.90}]},
                        {"label": "clock", "instances": [{"bbox": [820, 100, 950, 260], "confidence": 0.90}]},
                    ]
                }
            )
        if "INDEPENDENT, neutral local visual check" in prompt or "Revise ONLY" in prompt:
            raise AssertionError("Re-observation/revision must NOT run when all claims are supported!")
        return "The mug is on the left and closest to the lamp.\nAnswer: (a) mug\nBounding Box: [100, 400, 250, 600]"

    def logits(_img: Image.Image | None, _prompt: str, letters: Sequence[str]) -> dict[str, float]:
        return {ltr: (3.0 if ltr == "A" else -1.5) for ltr in letters}

    depth = MockDepthBackend(
        default_depth=0.5,
        box_depths=[([0.10, 0.40, 0.25, 0.60], 0.40), ([0.26, 0.35, 0.38, 0.65], 0.42)],
    )
    pipe = HSGGEVPVPipeline(MockVLMBackend(gen, logits), depth_backend=depth, config=make_ablation_config("full"))
    trace = pipe.run_one(q, _blank_image())

    assert trace.intervened is False
    assert trace.conflict_claim_ids == []
    assert trace.reobservations == []
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95
    assert depth.call_count == 1


def test_e2e_3hop_ego_perspective_conflict_repaired_with_reground() -> None:
    q = SpatialQuestion.from_row(
        {
            "id": 2,
            "image_path": "ego_3hop.jpg",
            "view": "ego",
            "hop": "3hop",
            "question": (
                "From the perspective of the person wearing white, which sitting person to his right "
                "is closest to him? "
                "<choice>(a) woman in red, (b) man in black, (c) child in blue, (d) woman in green</choice>"
            ),
            "answer": "(a) woman in red",
            "bbox": [64.0, 192.0, 128.0, 192.0],  # norm [0.10, 0.40, 0.30, 0.80]
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "ego",
                    "ego_anchor": "person wearing white",
                    "reasoning_steps": [
                        {
                            "step_text": "The person wearing white faces toward the camera.",
                            "visual_dependency": {
                                "type": "perspective",
                                "subject": "person wearing white",
                                "predicate": "facing",
                                "object": "facing the camera",
                                "view": "ego",
                                "ref_anchor": "person wearing white",
                            },
                        },
                        {
                            "step_text": "Man in black is to his right.",
                            "visual_dependency": {
                                "type": "position",
                                "subject": "man in black",
                                "predicate": "right_of",
                                "object": "him",
                                "view": "ego",
                                "ref_anchor": "person wearing white",
                            },
                        },
                    ],
                }
            )
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "entities": [
                        {"label": "person wearing white", "instances": [{"bbox": [420, 250, 580, 820], "confidence": 0.96}]},
                        {"label": "woman in red", "instances": [{"bbox": [100, 400, 300, 800], "attributes": ["sitting"], "confidence": 0.94}]},
                        {"label": "man in black", "instances": [{"bbox": [680, 400, 880, 800], "attributes": ["sitting"], "confidence": 0.94}]},
                        {"label": "child in blue", "instances": [{"bbox": [10, 450, 90, 750], "attributes": ["sitting"], "confidence": 0.90}]},
                        {"label": "woman in green", "instances": [{"bbox": [890, 420, 980, 780], "attributes": ["standing"], "confidence": 0.90}]},
                    ]
                }
            )
        if "INDEPENDENT, neutral local visual check" in prompt:
            # Verify prompt is genuinely neutral (must NOT leak upstream conflict diagnosis!).
            assert "Detected Conflict Diagnosis" not in prompt
            return json.dumps(
                {
                    "verified_fact": "The person wearing white faces the camera, so his right side is image left, where woman in red sits closest.",
                    "verified_predicate": "left_of",
                    "verified_target_label": "woman in red",
                    "ego_heading": "toward_camera",
                    "confidence": 0.95,
                }
            )
        if "Revise ONLY the conflicting reasoning step" in prompt:
            # Simulate Stage 5 fixing MCQ to (a) woman in red, but drawing a sloppy box!
            return json.dumps(
                {
                    "revised_reasoning": "Since the person in white faces the camera, his right is image left; woman in red is closest.",
                    "answer": "(a) woman in red",
                    "bounding_box": [10, 10, 80, 80],  # sloppy box -> IoU=0.0, Step 5b must rescue!
                }
            )
        if "Locate the EXACT object" in prompt:
            return "Bounding Box: [100, 400, 300, 800]"
        return "Man in black is on the right side.\nAnswer: (b) man in black\nBounding Box: [680, 400, 880, 800]"

    def logits(image: Image.Image | None, prompt: str, letters: Sequence[str]) -> dict[str, float]:
        if "Which direction is this person/object facing" in prompt or "guess which direction" in prompt:
            return {ltr: (3.0 if (ltr == "A" and image is not None) else 0.0) for ltr in letters}
        if image is not None:
            return {ltr: (2.8 if ltr == "A" else -1.0) for ltr in letters}
        return {ltr: (0.1 if ltr == "B" else 0.0) for ltr in letters}

    depth = MockDepthBackend(
        default_depth=0.5,
        box_depths=[
            ([0.42, 0.25, 0.58, 0.82], 0.40),
            ([0.10, 0.40, 0.30, 0.80], 0.42),
            ([0.68, 0.40, 0.88, 0.80], 0.45),
        ],
    )
    pipe = HSGGEVPVPipeline(MockVLMBackend(gen, logits), depth_backend=depth, config=make_ablation_config("full"))
    trace = pipe.run_one(q, _blank_image())

    assert trace.initial_mcq_correct is False
    assert trace.intervened is True
    assert any(v.conflict_type == "ego_perspective_conflict" for v in trace.verifications)
    assert trace.final_mcq_correct is True
    # Step 5b dedicated target re-grounding rescued the sloppy Stage-5 box from 0.0 to ~1.0!
    assert trace.reground_raw_response == "Bounding Box: [100, 400, 300, 800]"
    assert trace.final_iou is not None and trace.final_iou >= 0.95


def test_neutral_reobservation_aborts_false_positive_revision() -> None:
    # When optional require_reobs_disagreement=True is enabled and noisy depth triggers a false
    # geometry_conflict on in_front_of, neutral Stage-4 visual check confirming initial answer aborts Stage 5.
    q = SpatialQuestion.from_row(
        {
            "id": 55,
            "image_path": "abort.jpg",
            "view": "exo",
            "hop": "2hop",
            "question": "Which object is in front of the lamp? <choice>(a) mug, (b) book</choice>",
            "answer": "(a) mug",
            "bbox": [64.0, 192.0, 96.0, 96.0],  # norm [0.10, 0.40, 0.25, 0.60]
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "exo",
                    "ego_anchor": None,
                    "reasoning_steps": [
                        {
                            "step_text": "The mug is in front of the lamp.",
                            "visual_dependency": {
                                "type": "relation",
                                "subject": "mug",
                                "predicate": "in_front_of",
                                "object": "lamp",
                                "view": "exo",
                            },
                        }
                    ],
                }
            )
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "mug": [[100, 400, 250, 600]],
                    "lamp": [[260, 350, 380, 650]],
                    "book": [[390, 400, 500, 600]],
                }
            )
        if "INDEPENDENT, neutral local visual check" in prompt:
            # Neutral second-eye confirms mug really IS in front of the lamp!
            return json.dumps(
                {
                    "verified_fact": "The mug [S1] is clearly in front of the lamp.",
                    "verified_predicate": "in_front_of",
                    "verified_target_label": "mug",
                    "verified_target_tag": "S1",
                    "confidence": 0.92,
                }
            )
        if "Revise ONLY" in prompt:
            raise AssertionError("Stage 5 revision should be aborted when neutral re-observation confirms initial claim!")
        return "The mug is in front of the lamp.\nAnswer: (a) mug\nBounding Box: [100, 400, 250, 600]"

    def logits(_img: Image.Image | None, _prompt: str, letters: Sequence[str]) -> dict[str, float]:
        return {ltr: (1.5 if ltr == "A" else 0.0) for ltr in letters}

    # Noisy depth wrongly puts mug behind lamp (dz=+0.55 > 0.08 margin) -> false geometry_conflict!
    depth = MockDepthBackend(
        default_depth=0.5,
        box_depths=[
            ([0.10, 0.40, 0.25, 0.60], 0.95),
            ([0.26, 0.35, 0.38, 0.65], 0.40),
            ([0.39, 0.40, 0.50, 0.60], 0.40),
        ],
    )
    pipe = HSGGEVPVPipeline(
        MockVLMBackend(gen, logits),
        depth_backend=depth,
        config=make_ablation_config("full", require_reobs_disagreement=True),
    )
    trace = pipe.run_one(q, _blank_image())

    assert trace.conflict_claim_ids == ["c1"]
    assert trace.revision_aborted_by_reobs is True
    assert trace.intervened is False
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95


def test_e2e_multi_instance_disambiguation_repairs_bbox() -> None:
    q = SpatialQuestion.from_row(
        {
            "id": 2448,
            "image_path": "pans.jpg",
            "view": "exo",
            "hop": "2hop",
            "question": (
                "Which round or cylindrical object is on the right side of the image? "
                "<choice>(a) picture frame, (b) frying pan hanging on the wall, (c) red cup, (d) yellow box</choice>"
            ),
            "answer": "(b) frying pan hanging on the wall",
            "bbox": [512.0, 168.0, 64.0, 96.0],  # norm [0.80, 0.35, 0.90, 0.55]
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "exo",
                    "ego_anchor": None,
                    "reasoning_steps": [
                        {
                            "step_text": "The frying pan hanging on the wall is on the right side of the image.",
                            "visual_dependency": {
                                "type": "position",
                                "subject": "frying pan hanging on the wall",
                                "predicate": "on_right_side",
                                "object": None,
                                "view": "exo",
                            },
                        }
                    ],
                }
            )
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "entities": [
                        {
                            "label": "frying pan hanging on the wall",
                            "instances": [
                                {"bbox": [200, 400, 320, 560], "attributes": ["left side"], "confidence": 0.91},
                                {"bbox": [800, 350, 900, 550], "attributes": ["right side"], "confidence": 0.93},
                            ],
                        },
                        {"label": "picture frame", "instances": [{"bbox": [100, 100, 220, 260], "confidence": 0.9}]},
                        {"label": "red cup", "instances": [{"bbox": [450, 600, 520, 700], "confidence": 0.9}]},
                        {"label": "yellow box", "instances": [{"bbox": [300, 700, 420, 820], "confidence": 0.9}]},
                    ]
                }
            )
        if "INDEPENDENT, neutral local visual check" in prompt:
            return json.dumps(
                {
                    "verified_fact": "Instance [S2] is on the right side of the image while [S1] is on the left side.",
                    "verified_predicate": "on_right_side",
                    "verified_target_label": "frying pan hanging on the wall",
                    "verified_target_tag": "S2",
                    "confidence": 0.97,
                }
            )
        if "Revise ONLY the conflicting reasoning step" in prompt:
            return json.dumps(
                {
                    "revised_reasoning": "Select the right-side frying pan instance [S2] at [800, 350, 900, 550].",
                    "answer": "(b) frying pan hanging on the wall",
                    "bounding_box": [800, 350, 900, 550],
                }
            )
        if "Locate the EXACT object" in prompt:
            return "Bounding Box: [800, 350, 900, 550]"
        return "Frying pan is on the right.\nAnswer: (b) frying pan hanging on the wall\nBounding Box: [200, 400, 320, 560]"

    def logits(_img: Image.Image | None, _prompt: str, letters: Sequence[str]) -> dict[str, float]:
        return {ltr: (2.0 if ltr == "A" else -1.0) for ltr in letters}

    pipe = HSGGEVPVPipeline(MockVLMBackend(gen, logits), depth_backend=MockDepthBackend(), config=make_ablation_config("full"))
    trace = pipe.run_one(q, _blank_image())

    assert trace.initial_mcq_correct is True
    assert trace.initial_iou == 0.0
    assert trace.intervened is True
    assert trace.verifications[0].conflict_type == "multi_instance_ambiguity"
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95

    summary = summarize_traces([trace])
    assert summary["correction_diagnostics"]["joint_repairs"] == 1
    assert summary["correction_diagnostics"]["joint_regressions"] == 0
    assert summary["overall"]["delta_acc_at_iou50"] == 100.0
    subgraphs = export_scenealign_subgraphs([trace])
    assert len(subgraphs) == 1 and "1" in subgraphs[0]["step_subgraph_map"]


def test_ablation_baseline_only_uses_single_natural_call() -> None:
    q = SpatialQuestion.from_row(
        {
            "id": 9,
            "image_path": "a.jpg",
            "view": "exo",
            "hop": "2hop",
            "question": "Which object is on the left? <choice>(a) cup, (b) book</choice>",
            "answer": "(a) cup",
            "bbox": [64.0, 96.0, 128.0, 128.0],
        }
    )
    mock = MockVLMBackend(
        lambda _img, _p: "Cup is on the left.\nAnswer: (a) cup\nBounding Box: [100, 200, 300, 466]"
    )
    pipe = HSGGEVPVPipeline(mock, depth_backend=MockDepthBackend(), config=make_ablation_config("baseline_only"))
    trace = pipe.run_one(q, _blank_image())
    assert trace.vlm_calls == 1
    assert trace.intervened is False
    assert trace.final_mcq_correct is True


def test_bhep_two_level_hierarchy_and_predicate_aware_crd() -> None:
    q = SpatialQuestion.from_row(
        {
            "id": 77,
            "image_path": "bhep_sup.jpg",
            "view": "exo",
            "hop": "2hop",
            "question": (
                "Which object is farthest from the person wearing white? "
                "<choice>(a) lamp, (b) kettle, (c) mug, (d) book</choice>"
            ),
            "answer": "(b) kettle",
            "bbox": [32.0, 192.0, 96.0, 96.0],
        }
    )
    revision_prompts: list[str] = []

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "exo",
                    "ego_anchor": None,
                    "reasoning_steps": [
                        {
                            "step_text": "The reference person is wearing white.",
                            "visual_dependency": {
                                "type": "attribute",
                                "subject": "person wearing white",
                                "predicate": "has_attribute",
                                "object": "wearing white",
                                "view": "exo",
                            },
                        },
                        {
                            "step_text": "The lamp is farthest from the person wearing white.",
                            "visual_dependency": {
                                "type": "relation",
                                "subject": "lamp",
                                "predicate": "farthest_from",
                                "object": "person wearing white",
                                "view": "exo",
                            },
                        },
                    ],
                }
            )
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "person wearing white": [[750, 200, 920, 820]],
                    "lamp": [[450, 200, 540, 700]],
                    "kettle": [[50, 400, 200, 600]],
                    "mug": [[550, 450, 620, 560]],
                    "book": [[600, 500, 700, 620]],
                }
            )
        if "List up to 3 salient constituent parts" in prompt:
            return json.dumps(
                {
                    "parts": [
                        {"label": "white shirt", "bbox": [150, 200, 850, 650], "attributes": ["white", "short-sleeved"]}
                    ],
                    "parent_attributes": ["standing"],
                }
            )
        if "INDEPENDENT, neutral local visual check" in prompt:
            raise AssertionError("superlative_conflict should skip Stage-4 crop re-observation and use 3D ranking ledger!")
        if "Revise ONLY the conflicting reasoning step" in prompt:
            revision_prompts.append(prompt)
            return json.dumps(
                {
                    "revised_reasoning": "Kettle at [50, 400, 200, 600] is farthest.",
                    "answer": "(b) kettle",
                    "bounding_box": [50, 400, 200, 600],
                }
            )
        if "Locate the EXACT object" in prompt:
            return "Bounding Box: [50, 400, 200, 600]"
        return "Lamp looks far.\nAnswer: (a) lamp\nBounding Box: [450, 200, 540, 700]"

    def logits(image: Image.Image | None, prompt: str, letters: Sequence[str]) -> dict[str, float]:
        if "attribute" in prompt.lower() or "clearly yes" in prompt.lower():
            return {ltr: (2.6 if ltr == "A" else -1.2) for ltr in letters}
        if image is not None:
            return {ltr: (2.4 if ltr == "C" else -0.8) for ltr in letters}
        return {ltr: 0.0 for ltr in letters}

    mock = MockVLMBackend(gen, logits)
    depth = MockDepthBackend(
        default_depth=0.5,
        box_depths=[
            ([0.75, 0.20, 0.92, 0.82], 0.25),
            ([0.45, 0.20, 0.54, 0.70], 0.40),
            ([0.05, 0.40, 0.20, 0.60], 0.88),
        ],
    )
    pipe = HSGGEVPVPipeline(mock, depth_backend=depth, config=make_ablation_config("full"))
    trace = pipe.run_one(q, _blank_image())

    # 1. Verify genuine Level-2 BHEP child node & bottom-up parent attributes (triggered on explicit attribute claim).
    assert "white shirt" in trace.entities
    child = trace.entities["white shirt"][0]
    parent = trace.entities["person wearing white"][0]
    assert child.level == 2
    assert child.parent_id == parent.node_id
    assert any("white shirt" in attr for attr in parent.attributes)

    # 2. Verify Expert has competing candidates [C1..] AND degraded-2D Amateur has 2D bbox WITHOUT relative_depth!
    assert any("Green boxes [C1..]" in call["prompt"] for call in mock.logit_calls if call["has_image"])
    am_prompts = [call["prompt"] for call in mock.logit_calls if not call["has_image"]]
    assert am_prompts and all("bbox=" in p and "relative_depth=" not in p for p in am_prompts)

    # 3. Verify superlative_conflict skipped Stage-4 crop re-observation and passed 3D ranking ledger to Stage 5.
    assert trace.reobservations == []
    assert revision_prompts and "HSGG 3D Metric Rankings:" in revision_prompts[0]
    assert trace.intervened is True
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95


def test_multihop_prereq_filter_prevents_wrong_side_candidate_from_stealing_superlative() -> None:
    # Real 2-Hop scenario: "Which object ON THE LEFT SIDE of the image is FARTHEST from the refrigerator?"
    # Refrigerator is on center-left (x=0.40); gas stove is on RIGHT side (x=0.92, farther from fridge,
    # BUT violates Hop-1 on_left_side!); kettle is on far LEFT (x=0.08, TRUE answer!).
    # Without Hop-1 prerequisite filtering, gas stove steals rank #1 and falsely flags kettle as CONFLICT!
    q = SpatialQuestion.from_row(
        {
            "id": 27520,
            "image_path": "multihop_filter.jpg",
            "view": "exo",
            "hop": "2hop",
            "question": (
                "Which object on the left side of the image is farthest from the refrigerator? "
                "<choice>(a) floor lamp, (b) kettle, (c) gas stove</choice>"
            ),
            "answer": "(b) kettle",
            "bbox": [32.0, 216.0, 64.0, 96.0],  # norm [0.05, 0.45, 0.15, 0.65]
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "exo",
                    "ego_anchor": None,
                    "reasoning_steps": [
                        {
                            "step_text": "The kettle is on the left side of the image.",
                            "visual_dependency": {
                                "type": "position",
                                "subject": "kettle",
                                "predicate": "on_left_side",
                                "object": None,
                                "view": "exo",
                            },
                        },
                        {
                            "step_text": "Among left-side objects, the kettle is farthest from the refrigerator.",
                            "visual_dependency": {
                                "type": "relation",
                                "subject": "kettle",
                                "predicate": "farthest_from",
                                "object": "refrigerator",
                                "view": "exo",
                            },
                        },
                    ],
                }
            )
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "entities": [
                        {"label": "refrigerator", "instances": [{"bbox": [360, 150, 480, 850], "confidence": 0.95}]},
                        {"label": "floor lamp", "instances": [{"bbox": [250, 250, 320, 750], "confidence": 0.92}]},
                        {"label": "kettle", "instances": [{"bbox": [50, 450, 150, 650], "confidence": 0.95}]},
                        {"label": "gas stove", "instances": [{"bbox": [850, 450, 980, 800], "confidence": 0.95}]},
                    ]
                }
            )
        if "INDEPENDENT, neutral local visual check" in prompt or "Revise ONLY" in prompt:
            raise AssertionError("True multi-hop answer must NOT be falsely flagged when wrong-side gas stove is excluded!")
        return "Kettle is on the left and farthest from the refrigerator.\nAnswer: (b) kettle\nBounding Box: [50, 450, 150, 650]"

    def logits(_img: Image.Image | None, prompt: str, letters: Sequence[str]) -> dict[str, float]:
        if "on the left side of the image" in prompt:
            return {ltr: (2.5 if ltr == "A" else -1.0) for ltr in letters}
        # For farthest_from: B is 'farthest_from'
        return {ltr: (2.5 if ltr == "B" else -1.0) for ltr in letters}

    depth = MockDepthBackend(
        default_depth=0.5,
        box_depths=[
            ([0.36, 0.15, 0.48, 0.85], 0.40),
            ([0.25, 0.25, 0.32, 0.75], 0.42),
            ([0.05, 0.45, 0.15, 0.65], 0.50),
            ([0.85, 0.45, 0.98, 0.80], 0.95),  # gas stove much farther in 3D, but on RIGHT side!
        ],
    )
    pipe = HSGGEVPVPipeline(MockVLMBackend(gen, logits), depth_backend=depth, config=make_ablation_config("full"))
    trace = pipe.run_one(q, _blank_image())

    assert trace.intervened is False
    assert trace.conflict_claim_ids == []
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95


def test_camera_self_ego_viewer_handles_subject_and_object_without_ungrounded_conflict() -> None:
    q = SpatialQuestion.from_row(
        {
            "id": 2094,
            "image_path": "ego_camera.jpg",
            "view": "ego",
            "hop": "2hop",
            "question": (
                "From my perspective, which chair to my left is closest to me? "
                "<choice>(a) wooden chair, (b) red chair, (c) blue chair</choice>"
            ),
            "answer": "(a) wooden chair",
            "bbox": [64.0, 240.0, 128.0, 144.0],  # norm [0.10, 0.50, 0.30, 0.80]
        }
    )
    detector_prompts: list[str] = []

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "extracting an explicit visual premise checklist" in prompt:
            return json.dumps(
                {
                    "view": "ego",
                    "ego_anchor": "I",
                    "reasoning_steps": [
                        {
                            "step_text": "I am looking into the scene.",
                            "visual_dependency": {
                                "type": "perspective",
                                "subject": "I",
                                "predicate": "facing",
                                "object": "away_from_camera",
                                "view": "ego",
                                "ref_anchor": "I",
                            },
                        },
                        {
                            "step_text": "The red chair is to my left.",
                            "visual_dependency": {
                                "type": "position",
                                "subject": "red chair",
                                "predicate": "left_of",
                                "object": "me",
                                "view": "ego",
                                "ref_anchor": "I",
                            },
                        },
                        {
                            "step_text": "The red chair is closest to me.",
                            "visual_dependency": {
                                "type": "relation",
                                "subject": "red chair",
                                "predicate": "closest_to",
                                "object": "me",
                                "view": "ego",
                                "ref_anchor": "I",
                            },
                        },
                    ],
                }
            )
        if "Locate every visible instance" in prompt:
            detector_prompts.append(prompt)
            return json.dumps(
                {
                    "wooden chair": [[100, 500, 300, 800]],
                    "red chair": [[220, 420, 380, 680]],
                    "blue chair": [[720, 480, 900, 820]],
                }
            )
        if "Revise ONLY the conflicting reasoning step" in prompt:
            assert "HSGG 3D Metric Rankings:" in prompt
            return json.dumps(
                {
                    "revised_reasoning": "Among left-side chairs, wooden chair has smaller depth (0.20 vs 0.72), so it is closest.",
                    "answer": "(a) wooden chair",
                    "bounding_box": [100, 500, 300, 800],
                }
            )
        if "Locate the EXACT object" in prompt:
            return "Bounding Box: [100, 500, 300, 800]"
        return "Red chair is closest.\nAnswer: (b) red chair\nBounding Box: [220, 420, 380, 680]"

    def logits(_img: Image.Image | None, _prompt: str, letters: Sequence[str]) -> dict[str, float]:
        return {ltr: (2.0 if ltr == "A" else -0.5) for ltr in letters}

    depth = MockDepthBackend(
        default_depth=0.5,
        box_depths=[
            ([0.10, 0.50, 0.30, 0.80], 0.20),  # wooden chair (left, closest to camera)
            ([0.22, 0.42, 0.38, 0.68], 0.72),  # red chair (left, farther)
            ([0.72, 0.48, 0.90, 0.82], 0.12),  # blue chair (closest overall, but on RIGHT side!)
        ],
    )
    pipe = HSGGEVPVPipeline(MockVLMBackend(gen, logits), depth_backend=depth, config=make_ablation_config("full"))
    trace = pipe.run_one(q, _blank_image())

    # Detector never asked to locate camera-self pronouns ("I" / "me")
    assert detector_prompts and "'I'" not in detector_prompts[0] and "'me'" not in detector_prompts[0]
    # c1 ("I facing away_from_camera") and c2 ("red chair left_of me") are SUPPORTED (not entity_ungrounded!)
    assert trace.verifications[0].status == "SUPPORTED"
    assert trace.verifications[1].status == "SUPPORTED"
    # c3 ("red chair closest_to me") is caught as superlative_conflict (wooden chair wins after left-side filter!)
    assert trace.verifications[2].conflict_type == "superlative_conflict"
    assert trace.verifications[2].suggested_entity == "wooden chair"
    assert trace.reobservations == []
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95
