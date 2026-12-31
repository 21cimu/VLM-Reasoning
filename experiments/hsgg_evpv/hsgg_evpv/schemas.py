"""Typed schemas for the training-free HSGG + EVPV verification & correction pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any


CHOICE_BLOCK_RE = re.compile(r"<choice>(.*?)</choice>", re.IGNORECASE | re.DOTALL)
OPTION_ITEM_RE = re.compile(
    r"\(([a-dA-D])\)\s*([^()]+?)(?=(?:,\s*\([a-dA-D]\)|\s*\([a-dA-D]\)|$))"
)


def parse_options_from_question(question_text: str) -> dict[str, str]:
    """Extract (a)-(d) multiple-choice options from a MultihopSpatial question string."""
    match = CHOICE_BLOCK_RE.search(question_text)
    scope = match.group(1) if match else question_text
    options: dict[str, str] = {}
    for letter, label in OPTION_ITEM_RE.findall(scope):
        cleaned = label.strip().rstrip(",").strip()
        if cleaned:
            options[letter.lower()] = cleaned
    return options


def parse_resolution(value: Any) -> tuple[int, int] | None:
    """Parse '640x480' or [640, 480] into (width, height)."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    if isinstance(value, str) and "x" in value.lower():
        parts = value.lower().split("x", 1)
        try:
            return int(parts[0].strip()), int(parts[1].strip())
        except ValueError:
            return None
    return None


@dataclass
class SpatialQuestion:
    """One MultihopSpatial evaluation instance."""

    id: int | str
    image_path: str
    question: str
    options: dict[str, str] = field(default_factory=dict)
    hop: str = "2hop"
    view: str = "exo"
    answer: str = ""
    gt_bbox_xywh: list[float] | None = None
    image_resolution: tuple[int, int] | None = None
    question_tag: str = ""

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "SpatialQuestion":
        question_text = str(row.get("question", ""))
        options = row.get("options") or parse_options_from_question(question_text)
        raw_bbox = row.get("bbox")
        gt_bbox = [float(v) for v in raw_bbox] if isinstance(raw_bbox, list) and len(raw_bbox) == 4 else None
        return cls(
            id=row["id"],
            image_path=str(row["image_path"]).lstrip("/\\"),
            question=question_text,
            options={str(k).lower(): str(v) for k, v in options.items()},
            hop=str(row.get("hop", "unknown")).lower(),
            view=str(row.get("view", "exo")).lower(),
            answer=str(row.get("answer", "")),
            gt_bbox_xywh=gt_bbox,
            image_resolution=parse_resolution(row.get("image_resolution")),
            question_tag=str(row.get("question_tag", "")),
        )

    @property
    def answer_letter(self) -> str | None:
        m = re.search(r"\(([a-dA-D])\)", self.answer)
        if m:
            return m.group(1).lower()
        stripped = self.answer.strip().lower()
        return stripped if stripped in {"a", "b", "c", "d"} else None

    @property
    def stem(self) -> str:
        """Question stem without <choice> block and trailing bbox instruction."""
        text = CHOICE_BLOCK_RE.sub("", self.question)
        text = re.sub(
            r"\s*And provide the bounding box coordinate.*$",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return re.sub(r"\s+", " ", text).strip()


@dataclass
class VisualDependencyClaim:
    """Single explicit visual premise claim extracted from one reasoning step (EVPV)."""

    claim_id: str
    step_index: int
    claim_type: str  # attribute | position | relation | perspective
    subject: str
    predicate: str
    obj: str | None = None
    view: str = "exo"  # exo | ego
    ref_anchor: str | None = None
    candidates: list[str] = field(default_factory=list)
    raw_text: str = ""
    source: str = "policy"  # policy | fallback_extractor

    def to_triplet(self) -> list[str]:
        """Compact triplet representation for SceneAlign subgraph hooks."""
        return [self.subject, self.predicate, self.obj or self.ref_anchor or "image"]


@dataclass
class ReasoningStep:
    """One step in the frozen VLM's initial reasoning chain."""

    step_index: int
    step_text: str
    visual_dependency: VisualDependencyClaim | None = None


@dataclass
class InitialReasoningOutput:
    """Parsed output of Stage 1 (initial CoT + EVPV checklist + answer & bbox)."""

    steps: list[ReasoningStep] = field(default_factory=list)
    claims: list[VisualDependencyClaim] = field(default_factory=list)
    answer_letter: str | None = None
    answer_text: str | None = None
    pred_bbox_norm: list[float] | None = None
    ego_anchor: str | None = None
    raw_response: str = ""
    checklist_raw_response: str = ""
    parse_ok: bool = True


@dataclass
class EntityNode:
    """One grounded hierarchical scene entity constructed by on-demand HSGG BHEP."""

    node_id: str
    label: str
    bbox_norm: list[float]  # [x1, y1, x2, y2] in [0, 1]
    depth_median: float | None = None  # [0, 1], 0 = closest to camera, 1 = farthest
    depth_iqr: float | None = None
    level: int = 1
    parent_id: str | None = None
    attributes: list[str] = field(default_factory=list)
    confidence: float = 1.0
    source: str = "vlm_native"
    is_ambiguous_multi_instance: bool = False


@dataclass
class PairGeometryEvidence:
    """HSGG GA-RF + deterministic 2D/3D/Ego spatial geometry cues for a claim."""

    d_2d: float
    d_depth: float
    d_raw: float
    scale_factor: float
    d_final: float
    tau: float
    passed_garf: bool
    dx: float
    dy: float
    dz: float | None = None
    iou: float = 0.0
    geom_score: float | None = None
    geom_verdict: str = "NEUTRAL"  # SUPPORTED | CONTRADICTED | NEUTRAL
    geom_reason: str = ""
    ego_heading: str | None = None


@dataclass
class ContrastiveRelationScore:
    """HSGG GG-CRD output contrasting visually grounded Expert vs geometry-only Amateur."""

    claimed_predicate: str
    candidate_predicates: list[str]
    expert_probs: dict[str, float]
    amateur_probs: dict[str, float]
    contrastive_probs: dict[str, float]
    best_predicate: str
    claimed_prob: float
    best_prob: float
    amateur_claimed_prob: float
    hallucination_gap: float
    antonym_prob: float = 0.0
    effective_alpha: float = 0.0
    enabled: bool = True


@dataclass
class RelationEvidence:
    """Complete HSGG visual evidence package assembled for one EVPV claim."""

    claim_id: str
    subject_nodes: list[EntityNode] = field(default_factory=list)
    object_nodes: list[EntityNode] = field(default_factory=list)
    anchor_node: EntityNode | None = None
    candidate_nodes: dict[str, list[EntityNode]] = field(default_factory=dict)
    geometry: PairGeometryEvidence | None = None
    gg_crd: ContrastiveRelationScore | None = None
    attribute_support: float | None = None
    superlative_ranking: list[dict[str, Any]] = field(default_factory=list)
    scene_subgraph_triplets: list[list[str]] = field(default_factory=list)


@dataclass
class ClaimVerification:
    """Local EVPV verification verdict for one visual dependency claim."""

    claim_id: str
    step_index: int
    predicate: str
    p_entity: float
    p_geom: float | None
    p_crd: float | None
    reliability_p: float
    local_gate_alpha: float = 0.5  # EVPV Eq. (9) localized to claim j: sigmoid(beta*(p_j - tau))
    status: str = "UNCERTAIN"  # SUPPORTED | CONFLICT | UNCERTAIN
    conflict_type: str | None = None
    suggested_predicate: str | None = None
    suggested_entity: str | None = None
    evidence_summary: str = ""


@dataclass
class ReobservationResult:
    """Outcome of Stage 4 targeted local ROI + SoM re-observation for one conflict."""

    claim_id: str
    roi_bbox_norm: list[float]
    som_legend: list[dict[str, Any]] = field(default_factory=list)
    verified_fact: str = ""
    verified_predicate: str | None = None
    verified_target_label: str | None = None
    verified_target_bbox_norm: list[float] | None = None
    ego_heading: str | None = None
    confidence: float = 0.5
    raw_response: str = ""


@dataclass
class PipelineConfig:
    """Configuration and ablation switches for the HSGG + EVPV pipeline."""

    # HSGG hyper-parameters (defaults from HSGG paper Appendix A)
    garf_tau: float = 0.3
    crd_alpha: float = 1.0
    geometric_crd_alpha: float = 0.5  # Base weight for degraded-2D adaptive contrast on geometric predicates
    crd_beta: float = 0.1
    bhep_max_depth: int = 2  # On-demand root + attribute/part level

    # Local EVPV thresholds & EVPV Eq. (9) reliability gating parameters
    support_threshold: float = 0.65
    conflict_threshold: float = 0.45
    antonym_veto_threshold: float = 0.55
    geom_protect_threshold: float = 0.80  # Hard verified geometry cannot be overturned by CRD alone
    evpv_gate_tau: float = 0.5
    evpv_gate_beta: float = 10.0
    uncertain_triggers_reobserve: bool = False

    # Active local re-observation & revision controls
    max_reobserve_claims: int = 2
    roi_padding: float = 0.10
    snap_bbox_to_verified_entity: bool = True
    require_reobs_disagreement: bool = True  # Abort revision if neutral re-observation confirms initial claim

    # Ablation switches
    decoupled_stage1: bool = True  # Step 1a natural CoT + Step 1b pure-text checklist extraction
    enable_bhep_attributes: bool = True
    enable_garf: bool = True
    enable_gg_crd: bool = True
    enable_local_reobserve: bool = True
    enable_revision: bool = True
    enable_target_reground: bool = True  # Step 5b dedicated target bbox re-grounding after revision
    verification_mode: str = "local"  # local | global

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineTrace:
    """Full auditable trace for one MultihopSpatial question (with SceneAlign/RelPRM hooks)."""

    question_id: int | str
    image_path: str
    hop: str
    view: str
    question: str
    gt_answer: str
    gt_bbox_xywh: list[float] | None
    initial: InitialReasoningOutput
    entities: dict[str, list[EntityNode]] = field(default_factory=dict)
    evidences: list[RelationEvidence] = field(default_factory=list)
    verifications: list[ClaimVerification] = field(default_factory=list)
    global_evpv_reliability: float = 1.0
    global_evpv_gate_alpha: float = 1.0
    intervened: bool = False
    conflict_claim_ids: list[str] = field(default_factory=list)
    reobservations: list[ReobservationResult] = field(default_factory=list)
    revision_aborted_by_reobs: bool = False
    revision_raw_response: str = ""
    reground_raw_response: str = ""
    final_answer_letter: str | None = None
    final_answer_text: str | None = None
    final_bbox_norm: list[float] | None = None
    # SceneAlign hook: step_index -> local scene subgraph triplets referenced in that step
    step_subgraph_map: dict[str, list[list[str]]] = field(default_factory=dict)
    # Evaluation fields (filled when GT is present)
    initial_mcq_correct: bool | None = None
    initial_iou: float | None = None
    final_mcq_correct: bool | None = None
    final_iou: float | None = None
    vlm_calls: int = 0
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
