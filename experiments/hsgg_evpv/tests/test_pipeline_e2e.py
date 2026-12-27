"""End-to-end tests for HSGG + EVPV: early-exit, 2-hop, 3-hop Ego, multi-instance & ablations."""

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
        if "targeted LOCAL visual re-observation" in prompt or "Revise ONLY" in prompt:
            raise AssertionError("Re-observation/revision must NOT run when all claims are supported!")
        return json.dumps(
            {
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
                "answer": "(a) mug",
                "bounding_box": [100, 400, 250, 600],
            }
        )

    def logits(_img: Image.Image | None, _prompt: str, letters: Sequence[str]) -> dict[str, float]:
        # Option A is always claimed predicate here -> strongly supported by Expert.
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


def test_e2e_3hop_ego_perspective_conflict_repaired() -> None:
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
            "bbox": [64.0, 192.0, 128.0, 192.0],  # norm [0.10, 0.40, 0.30, 0.80] (image LEFT = anchor's RIGHT!)
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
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
        if "targeted LOCAL visual re-observation" in prompt:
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
            return json.dumps(
                {
                    "revised_reasoning": "Since the person in white faces the camera, his right is the image left; woman in red [100, 400, 300, 800] is closest.",
                    "answer": "(a) woman in red",
                    "bounding_box": [100, 400, 300, 800],
                }
            )
        # Initial VLM forgets ego flip and picks man in black on image right!
        return json.dumps(
            {
                "reasoning_steps": [
                    {
                        "step_text": "The person wearing white faces toward the camera.",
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
                        "step_text": "Man in black is to his right.",
                        "visual_dependency": {
                            "type": "position",
                            "subject": "man in black",
                            "predicate": "right_of",
                            "object": "person wearing white",
                            "view": "ego",
                            "ref_anchor": "person wearing white",
                        },
                    },
                ],
                "answer": "(b) man in black",
                "bounding_box": [680, 400, 880, 800],
            }
        )

    def logits(image: Image.Image | None, prompt: str, letters: Sequence[str]) -> dict[str, float]:
        if "Which direction is this person/object facing" in prompt or "guess which direction" in prompt:
            # 'A' = toward_camera
            return {ltr: (3.0 if (ltr == "A" and image is not None) else 0.0) for ltr in letters}
        # For man in black right_of person wearing white (ego): Expert sees A=left_of, Amateur hallucinates B=right_of
        if image is not None:
            return {ltr: (2.8 if ltr == "A" else -1.0) for ltr in letters}
        return {ltr: (2.2 if ltr == "B" else -0.5) for ltr in letters}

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
    assert trace.final_iou is not None and trace.final_iou >= 0.95


def test_e2e_multi_instance_disambiguation_repairs_bbox() -> None:
    # Mirrors real MultihopSpatial id=2448 failure: right MCQ answer, wrong instance bbox (IoU=0 -> IoU~1).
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
            "bbox": [512.0, 168.0, 64.0, 96.0],  # norm [0.80, 0.35, 0.90, 0.55] (right-side pan!)
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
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
        if "targeted LOCAL visual re-observation" in prompt:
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
        # Initial VLM gets answer text right, but grounds the LEFT frying pan [200, 400, 320, 560]!
        return json.dumps(
            {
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
                "answer": "(b) frying pan hanging on the wall",
                "bounding_box": [200, 400, 320, 560],
            }
        )

    def logits(_img: Image.Image | None, _prompt: str, letters: Sequence[str]) -> dict[str, float]:
        # Primary selected instance S1 is on left side ('A'=on_left_side, 'B'=on_right_side).
        return {ltr: (2.0 if ltr == "A" else -1.0) for ltr in letters}

    pipe = HSGGEVPVPipeline(MockVLMBackend(gen, logits), depth_backend=MockDepthBackend(), config=make_ablation_config("full"))
    trace = pipe.run_one(q, _blank_image())

    assert trace.initial_mcq_correct is True
    assert trace.initial_iou == 0.0
    assert trace.intervened is True
    assert trace.verifications[0].conflict_type == "multi_instance_ambiguity"
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95

    # Verify stratified summary & SceneAlign subgraph export on this trace.
    summary = summarize_traces([trace])
    assert summary["correction_diagnostics"]["joint_repairs"] == 1
    assert summary["correction_diagnostics"]["joint_regressions"] == 0
    assert summary["overall"]["delta_acc_at_iou50"] == 100.0
    subgraphs = export_scenealign_subgraphs([trace])
    assert len(subgraphs) == 1 and "1" in subgraphs[0]["step_subgraph_map"]


def test_ablation_baseline_only_skips_hsgg_and_revision() -> None:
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
        lambda _img, _p: json.dumps({"reasoning_steps": [], "answer": "(a) cup", "bounding_box": [100, 200, 300, 466]})
    )
    pipe = HSGGEVPVPipeline(mock, depth_backend=MockDepthBackend(), config=make_ablation_config("baseline_only"))
    trace = pipe.run_one(q, _blank_image())
    assert trace.vlm_calls == 1
    assert trace.intervened is False
    assert trace.final_mcq_correct is True


def test_bhep_two_level_hierarchy_and_superlative_candidate_context() -> None:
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
            "bbox": [32.0, 192.0, 96.0, 96.0],  # norm [0.05, 0.40, 0.20, 0.60]
        }
    )

    def gen(_img: Image.Image | None, prompt: str) -> str:
        if "Locate every visible instance" in prompt:
            return json.dumps(
                {
                    "entities": [
                        {"label": "person wearing white", "instances": [{"bbox": [750, 200, 920, 820], "confidence": 0.95}]},
                        {"label": "lamp", "instances": [{"bbox": [450, 200, 540, 700], "confidence": 0.90}]},
                        {"label": "kettle", "instances": [{"bbox": [50, 400, 200, 600], "confidence": 0.93}]},
                        {"label": "mug", "instances": [{"bbox": [550, 450, 620, 560], "confidence": 0.90}]},
                        {"label": "book", "instances": [{"bbox": [600, 500, 700, 620], "confidence": 0.90}]},
                    ]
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
        if "targeted LOCAL visual re-observation" in prompt:
            return json.dumps(
                {
                    "verified_fact": "Kettle [C2] is clearly farthest from the person wearing white.",
                    "verified_predicate": "farthest_from",
                    "verified_target_label": "kettle",
                    "verified_target_tag": "C2",
                    "confidence": 0.96,
                }
            )
        if "Revise ONLY the conflicting reasoning step" in prompt:
            return json.dumps(
                {
                    "revised_reasoning": "Kettle at [50, 400, 200, 600] is farthest.",
                    "answer": "(b) kettle",
                    "bounding_box": [50, 400, 200, 600],
                }
            )
        return json.dumps(
            {
                "reasoning_steps": [
                    {
                        "step_text": "The lamp is farthest from the person wearing white.",
                        "visual_dependency": {
                            "type": "relation",
                            "subject": "lamp",
                            "predicate": "farthest_from",
                            "object": "person wearing white",
                            "view": "exo",
                        },
                    }
                ],
                "answer": "(a) lamp",
                "bounding_box": [450, 200, 540, 700],
            }
        )

    def logits(image: Image.Image | None, prompt: str, letters: Sequence[str]) -> dict[str, float]:
        if image is not None:
            return {ltr: (2.4 if ltr == "C" else -0.8) for ltr in letters}
        return {ltr: (1.6 if ltr == "B" else 0.0) for ltr in letters}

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

    # 1. Verify genuine Level-2 BHEP child node with parent_id & bottom-up parent attributes.
    assert "white shirt" in trace.entities
    child = trace.entities["white shirt"][0]
    parent = trace.entities["person wearing white"][0]
    assert child.level == 2
    assert child.parent_id == parent.node_id
    assert any("white shirt" in attr for attr in parent.attributes)
    assert any("standing" in attr for attr in parent.attributes)

    # 2. Verify superlative GG-CRD prompts included competing candidates [C1..] in both Expert and Amateur.
    assert any("Green boxes [C1..]" in call["prompt"] for call in mock.logit_calls if call["has_image"])
    assert any("Candidate [C1]" in call["prompt"] for call in mock.logit_calls if not call["has_image"])

    # 3. Verify repair succeeded.
    assert trace.intervened is True
    assert trace.final_mcq_correct is True
    assert trace.final_iou is not None and trace.final_iou >= 0.95
