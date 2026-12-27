"""End-to-end training-free HSGG + EVPV verification & active local correction pipeline."""

from __future__ import annotations

import time
from typing import Any

from PIL import Image

from .checklist import build_initial_checklist_prompt, parse_initial_reasoning
from .corrector import (
    reobserve_conflict,
    revise_reasoning_and_answer,
    select_claims_for_reobservation,
)
from .geometry import coco_xywh_to_norm_xyxy, compute_iou
from .hsgg_evidence import (
    DepthBackend,
    DetectorBackend,
    OnDemandHSGGBuilder,
    VLMBackend,
)
from .local_evpv import compute_evpv_gate, verify_all_claims
from .schemas import (
    PipelineConfig,
    PipelineTrace,
    RelationEvidence,
    ReobservationResult,
    SpatialQuestion,
)


def _score_against_gt(
    question: SpatialQuestion,
    image_size: tuple[int, int],
    pred_letter: str | None,
    pred_bbox_norm: list[float] | None,
) -> tuple[bool | None, float | None]:
    gt_letter = question.answer_letter
    mcq_correct = (pred_letter == gt_letter) if (gt_letter is not None and pred_letter is not None) else (
        False if gt_letter is not None else None
    )
    iou: float | None = None
    if question.gt_bbox_xywh is not None and pred_bbox_norm is not None:
        gt_norm = coco_xywh_to_norm_xyxy(question.gt_bbox_xywh, image_size[0], image_size[1])
        iou = round(compute_iou(pred_bbox_norm, gt_norm), 4)
    return mcq_correct, iou


class HSGGEVPVPipeline:
    """Orchestrates Stages 1-5 of training-free HSGG + EVPV spatial reasoning correction."""

    def __init__(
        self,
        vlm: VLMBackend,
        depth_backend: DepthBackend | None = None,
        detector: DetectorBackend | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.vlm = vlm
        self.depth_backend = depth_backend
        self.detector = detector
        self.config = config or PipelineConfig()

    def run_one(self, question: SpatialQuestion, image: Image.Image) -> PipelineTrace:
        t0 = time.perf_counter()
        vlm_calls = 0

        # Stage 1: Initial reasoning + EVPV visual dependency checklist
        init_prompt = build_initial_checklist_prompt(question)
        init_raw = self.vlm.generate(image, init_prompt, max_new_tokens=640)
        vlm_calls += 1
        initial = parse_initial_reasoning(init_raw, question)

        init_correct, init_iou = _score_against_gt(
            question, image.size, initial.answer_letter, initial.pred_bbox_norm
        )

        # Baseline-only shortcut (useful for clean controlled ablation on the same prompt).
        baseline_only = (
            not self.config.enable_garf
            and not self.config.enable_gg_crd
            and not self.config.enable_local_reobserve
            and not self.config.enable_revision
        )
        if baseline_only or not initial.claims:
            return PipelineTrace(
                question_id=question.id,
                image_path=question.image_path,
                hop=question.hop,
                view=question.view,
                question=question.question,
                gt_answer=question.answer,
                gt_bbox_xywh=question.gt_bbox_xywh,
                initial=initial,
                final_answer_letter=initial.answer_letter,
                final_answer_text=initial.answer_text,
                final_bbox_norm=initial.pred_bbox_norm,
                initial_mcq_correct=init_correct,
                initial_iou=init_iou,
                final_mcq_correct=init_correct,
                final_iou=init_iou,
                vlm_calls=vlm_calls,
                elapsed_sec=round(time.perf_counter() - t0, 4),
            )

        # Stage 2: On-Demand HSGG visual evidence construction
        hsgg = OnDemandHSGGBuilder(
            vlm=self.vlm,
            depth_backend=self.depth_backend,
            detector=self.detector,
            config=self.config,
        )
        entities, evidences = hsgg.build_evidence(image, question, initial)
        vlm_calls += hsgg.vlm_calls

        # SceneAlign hook: map each reasoning step -> HSGG local scene subgraph triplets
        step_subgraph_map: dict[str, list[list[str]]] = {}
        ev_by_id: dict[str, RelationEvidence] = {ev.claim_id: ev for ev in evidences}
        for claim in initial.claims:
            ev = ev_by_id.get(claim.claim_id)
            triplets = list(ev.scene_subgraph_triplets) if ev else [claim.to_triplet()]
            step_subgraph_map.setdefault(str(claim.step_index), []).extend(triplets)

        # Stage 3: Local EVPV per-relation verification
        verifications, global_r = verify_all_claims(
            claims=initial.claims,
            evidences=evidences,
            config=self.config,
            initial_pred_bbox_norm=initial.pred_bbox_norm,
            image_size=image.size,
        )
        global_gate = compute_evpv_gate(
            global_r, tau=self.config.evpv_gate_tau, beta=self.config.evpv_gate_beta
        )

        # Conflict Gate: early exit when all verified claims are consistent
        flagged = select_claims_for_reobservation(verifications, global_r, self.config)
        conflict_ids = [v.claim_id for v in flagged]

        reobservations: list[ReobservationResult] = []
        revision_raw = ""
        intervened = False
        final_letter = initial.answer_letter
        final_text = initial.answer_text
        final_bbox = initial.pred_bbox_norm

        if flagged and self.config.enable_revision:
            intervened = True
            claim_by_id = {c.claim_id: c for c in initial.claims}

            # Stage 4: Targeted local ROI + SoM re-observation on conflicting relations
            if self.config.enable_local_reobserve:
                for ver in flagged:
                    claim = claim_by_id[ver.claim_id]
                    ev = ev_by_id.get(ver.claim_id, RelationEvidence(claim_id=ver.claim_id))
                    reobs = reobserve_conflict(
                        vlm=self.vlm,
                        image=image,
                        question=question,
                        claim=claim,
                        evidence=ev,
                        verification=ver,
                        config=self.config,
                    )
                    vlm_calls += 1
                    reobservations.append(reobs)

            # Stage 5: Targeted revision & final grounded answer
            final_letter, final_text, final_bbox, revision_raw = revise_reasoning_and_answer(
                vlm=self.vlm,
                image=image,
                question=question,
                initial=initial,
                verifications=verifications,
                reobservations=reobservations,
                entities=entities,
                config=self.config,
            )
            vlm_calls += 1

        final_correct, final_iou = _score_against_gt(
            question, image.size, final_letter, final_bbox
        )

        return PipelineTrace(
            question_id=question.id,
            image_path=question.image_path,
            hop=question.hop,
            view=question.view,
            question=question.question,
            gt_answer=question.answer,
            gt_bbox_xywh=question.gt_bbox_xywh,
            initial=initial,
            entities=entities,
            evidences=evidences,
            verifications=verifications,
            global_evpv_reliability=global_r,
            global_evpv_gate_alpha=global_gate,
            intervened=intervened,
            conflict_claim_ids=conflict_ids,
            reobservations=reobservations,
            revision_raw_response=revision_raw,
            final_answer_letter=final_letter,
            final_answer_text=final_text,
            final_bbox_norm=final_bbox,
            step_subgraph_map=step_subgraph_map,
            initial_mcq_correct=init_correct,
            initial_iou=init_iou,
            final_mcq_correct=final_correct,
            final_iou=final_iou,
            vlm_calls=vlm_calls,
            elapsed_sec=round(time.perf_counter() - t0, 4),
        )


def make_ablation_config(ablation: str, **overrides: Any) -> PipelineConfig:
    """Create standard ablation presets for controlled experiments."""
    presets: dict[str, dict[str, Any]] = {
        "full": {},
        "baseline_only": {
            "enable_bhep_attributes": False,
            "enable_garf": False,
            "enable_gg_crd": False,
            "enable_local_reobserve": False,
            "enable_revision": False,
        },
        "no_crd": {
            "enable_gg_crd": False,
        },
        "no_garf": {
            "enable_garf": False,
        },
        "no_reobserve": {
            "enable_local_reobserve": False,
        },
        "global_evpv": {
            "verification_mode": "global",
        },
    }
    if ablation not in presets:
        raise ValueError(f"Unknown ablation preset '{ablation}'. Choose from: {sorted(presets)}")
    params = dict(presets[ablation])
    params.update(overrides)
    return PipelineConfig(**params)
