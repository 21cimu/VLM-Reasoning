"""Unit tests for server asset manifest freezing, crash-safe resume, and suite aggregation."""

from __future__ import annotations

import json
from pathlib import Path

from eval_hsgg_evpv import (
    load_completed_shard_records,
    summarize_merged_predictions,
    summarize_suite_results,
)
from prepare_assets import build_frozen_manifest


def _synthetic_4500_like_rows() -> list[dict]:
    rows = []
    idx = 1
    for hop in ("1hop", "2hop", "3hop"):
        for view in ("ego", "exo"):
            for k in range(80):
                rows.append(
                    {
                        "id": idx,
                        "image_path": f"{hop}_{view}_{k:03d}.jpg",
                        "view": view,
                        "hop": hop,
                        "question": f"Q{idx}",
                        "answer": "(a) obj",
                        "bbox": [10.0, 10.0, 50.0, 50.0],
                    }
                )
                idx += 1
    return rows


def test_build_frozen_manifest_is_deterministic_and_balanced_23hop() -> None:
    rows = _synthetic_4500_like_rows()
    m1 = build_frozen_manifest(rows, mode="dev", seed=20261227, dev_limit=200)
    m2 = build_frozen_manifest(rows, mode="dev", seed=20261227, dev_limit=200)
    assert [r["id"] for r in m1] == [r["id"] for r in m2]
    assert len(m1) == 200
    strata = {}
    for r in m1:
        key = (r["hop"], r["view"])
        strata[key] = strata.get(key, 0) + 1
    assert strata == {
        ("2hop", "ego"): 50,
        ("2hop", "exo"): 50,
        ("3hop", "ego"): 50,
        ("3hop", "exo"): 50,
    }

    m_23 = build_frozen_manifest(rows, mode="full_23hop")
    assert all(r["hop"] in {"2hop", "3hop"} for r in m_23)
    assert len(m_23) == 320


def test_load_completed_shard_records_ignores_corrupt_tail_and_aligns_ids(tmp_path: Path) -> None:
    traces = tmp_path / "traces.jsonl"
    preds = tmp_path / "predictions.jsonl"

    traces.write_text(
        json.dumps({"question_id": 10, "val": "ok"}) + "\n"
        + json.dumps({"question_id": 11, "val": "only_trace"}) + "\n"
        + '{"question_id": 12, "truncated": ',  # simulated crash partial line
        encoding="utf-8",
    )
    preds.write_text(
        json.dumps({"id": 10, "score": True}) + "\n",
        encoding="utf-8",
    )

    done_traces, done_preds = load_completed_shard_records(traces, preds)
    assert set(done_traces.keys()) == {"10"}
    assert set(done_preds.keys()) == {"10"}
    assert done_preds["10"]["score"] is True


def test_summarize_suite_results_generates_json_and_markdown_table(tmp_path: Path) -> None:
    base_rows = [
        {
            "id": 1, "hop": "2hop", "view": "exo",
            "initial_prediction": "(b) wrong", "initial_score": False, "initial_iou": 0.0,
            "prediction": "(b) wrong", "score": False, "iou": 0.0,
            "pred_bbox": [0.1, 0.1, 0.2, 0.2], "intervened": False, "vlm_calls": 1,
        },
        {
            "id": 2, "hop": "3hop", "view": "ego",
            "initial_prediction": "(a) ok", "initial_score": True, "initial_iou": 0.8,
            "prediction": "(a) ok", "score": True, "iou": 0.8,
            "pred_bbox": [0.2, 0.2, 0.4, 0.4], "intervened": False, "vlm_calls": 1,
        },
    ]
    full_rows = [
        {
            "id": 1, "hop": "2hop", "view": "exo",
            "initial_prediction": "(b) wrong", "initial_score": False, "initial_iou": 0.0,
            "prediction": "(a) right", "score": True, "iou": 0.85,
            "pred_bbox": [0.1, 0.1, 0.2, 0.2], "intervened": True, "vlm_calls": 7,
        },
        {
            "id": 2, "hop": "3hop", "view": "ego",
            "initial_prediction": "(a) ok", "initial_score": True, "initial_iou": 0.8,
            "prediction": "(a) ok", "score": True, "iou": 0.8,
            "pred_bbox": [0.2, 0.2, 0.4, 0.4], "intervened": False, "vlm_calls": 4,
        },
    ]

    for name, rows in (("baseline_only", base_rows), ("full", full_rows)):
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps(summarize_merged_predictions(rows)), encoding="utf-8")

    payload, md = summarize_suite_results(tmp_path, ["baseline_only", "full"])
    assert len(payload["rows"]) == 2
    assert payload["rows"][0]["acc_at_50"] == 50.0
    assert payload["rows"][1]["acc_at_50"] == 100.0
    assert payload["rows"][1]["net_gain"] == 1
    assert (tmp_path / "suite_summary.md").is_file()
    assert (tmp_path / "suite_summary.json").is_file()
    assert "| `full` | 2 | 100.00 | 100.00 |" in md
