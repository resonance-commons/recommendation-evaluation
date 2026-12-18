import json
import math
import subprocess
import sys

import pytest

from recommendation_evaluation import baseline, evaluate, temporal_split


def record(rid, values=None, *, group=None, available=True, space="toy:1"):
    return {
        "schema_version": "1.0.0",
        "recording_id": rid,
        "available": available,
        "recording_group_id": group,
        "embedding": {"space_id": space, "dimensions": len(values), "values": values}
        if values
        else None,
    }


def event(rid, when, *, user="u", kind="like"):
    return {
        "schema_version": "1.0.0",
        "recording_id": rid,
        "event": kind,
        "occurred_at": when,
        "user_id": user,
    }


def test_hand_calculated_metrics_and_explicit_missing_novelty():
    catalog = [record("a", [1, 0]), record("b", [0, 1]), record("c", [-1, 0]), record("d", [0, -1])]
    result = evaluate(
        [
            {
                "user_id": "u",
                "ranked_recording_ids": ["a", "b"],
                "relevant_recording_ids": ["b", "c"],
                "training_recording_ids": ["d"],
            }
        ],
        catalog,
        k=2,
    )
    metrics = result["aggregate"]
    assert metrics["precision_at_k"] == 0.5
    assert metrics["recall_at_k"] == 0.5
    assert metrics["ndcg_at_k"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert metrics["intra_list_diversity"] == pytest.approx(1)
    assert metrics["catalog_coverage"] == 0.5
    assert metrics["novelty_bits"] is None


def test_duplicates_consume_original_top_k_slots():
    catalog = [
        record("a", [1, 0], group="same"),
        record("a2", [1, 0], group="same"),
        record("b", [0, 1]),
    ]
    run = {"ranked_recording_ids": ["a", "a2", "b"], "relevant_recording_ids": ["b"]}
    result = evaluate([run], catalog, k=2)["users"][0]
    assert result["precision_at_k"] == 0
    assert result["ndcg_at_k"] == 0
    assert result["duplicate_recommendations_removed"] == 1
    assert result["returned"] == 2 and result["unique_returned"] == 1


def test_temporal_split_removes_user_duplicate_groups_but_not_other_users():
    catalog = [record("a", group="same"), record("a2", group="same"), record("b")]
    events = [
        event("a", "2026-01-01T00:00:00Z"),
        event("a2", "2026-01-03T00:00:00Z"),
        event("a2", "2026-01-03T01:00:00Z", user="other"),
        event("b", "2026-01-04T00:00:00Z"),
        event("b", "2026-01-05T00:00:00Z", kind="dislike"),
    ]
    split = temporal_split(events, catalog, "2026-01-02T00:00:00Z")
    assert len(split["dropped_duplicate_group_events"]) == 1
    assert split["heldout_by_user"] == {"other": ["a2"]}
    assert len(split["train_events"]) == 1


def test_direct_evaluation_rejects_group_leakage_and_unknown_ids():
    catalog = [record("a", group="same"), record("a2", group="same")]
    with pytest.raises(ValueError, match="leakage"):
        evaluate(
            [
                {
                    "ranked_recording_ids": ["a2"],
                    "relevant_recording_ids": ["a2"],
                    "training_recording_ids": ["a"],
                }
            ],
            catalog,
        )
    with pytest.raises(ValueError, match="missing from the catalog"):
        evaluate([{"ranked_recording_ids": ["missing"], "relevant_recording_ids": []}], catalog)


def test_null_metrics_short_lists_and_incompatible_diversity():
    catalog = [record("a", [1, 0]), record("b", [1, 0], space="other")]
    empty_truth = evaluate(
        [{"ranked_recording_ids": ["a"], "relevant_recording_ids": []}], catalog, k=20
    )
    assert empty_truth["aggregate"]["recall_at_k"] is None
    assert empty_truth["users"][0]["leakage_check"] == "not_checked_missing_training_ids"
    result = evaluate(
        [{"ranked_recording_ids": ["a", "b"], "relevant_recording_ids": ["a"]}], catalog, k=4
    )
    assert result["aggregate"]["precision_at_k"] == 0.25
    assert result["aggregate"]["intra_list_diversity"] is None
    assert result["users"][0]["diversity_unavailable"] == "incompatible_embedding_spaces"


def test_reference_baselines_are_seeded_available_and_group_deduplicated():
    catalog = [
        record("a", [1, 0], group="same"),
        record("a2", [1, 0], group="same"),
        record("b", [0, 1]),
        record("offline", [1, 0], available=False),
    ]
    assert baseline(catalog, method="random", seed=3) == baseline(catalog, method="random", seed=3)
    assert len(baseline(catalog, method="random")) == 2
    assert baseline(catalog, method="popular", training_counts={"b": 3})[0] == "b"
    assert baseline(
        catalog,
        method="content",
        embedding={"space_id": "toy:1", "dimensions": 2, "values": [1, 0]},
        exclude_ids=["a"],
    ) == ["b"]
    with pytest.raises(ValueError, match="requires explicit"):
        baseline(catalog, method="popular")


def test_novelty_requires_counts_and_cli_runs(tmp_path):
    catalog = [record("a", [1, 0]), record("b", [0, 1])]
    runs = [
        {
            "ranked_recording_ids": ["b"],
            "relevant_recording_ids": ["b"],
            "training_recording_ids": ["a"],
        }
    ]
    expected = evaluate(runs, catalog, k=1, training_counts={"a": 2})
    assert expected["aggregate"]["novelty_bits"] == pytest.approx(2)
    c = tmp_path / "catalog.json"
    c.write_text(json.dumps(catalog))
    r = tmp_path / "runs.json"
    r.write_text(json.dumps(runs))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "recommendation_evaluation.cli",
            "evaluate",
            "--runs",
            str(r),
            "--catalog",
            str(c),
            "--top-k",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["aggregate"]["recall_at_k"] == 1


def test_runs_envelope_requires_a_supported_schema_major():
    catalog = [record("a", [1, 0])]
    runs = [{"ranked_recording_ids": ["a"], "relevant_recording_ids": ["a"]}]
    with pytest.raises(ValueError, match="runs schema_version"):
        evaluate({"schema_version": "2.0.0", "runs": runs}, catalog)
    with pytest.raises(ValueError, match="runs schema_version"):
        evaluate({"runs": runs}, catalog)
    result = evaluate({"schema_version": "1.3.0", "runs": runs, "future_field": 42}, catalog)
    assert result["aggregate"]["recall_at_k"] == 1
