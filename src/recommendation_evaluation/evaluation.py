"""Offline ranking metrics with chronological and known-duplicate safeguards."""

import math
import random
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations

import numpy as np

from ._common import identifier, recordings, schema_version, vector


def _time(value):
    if not isinstance(value, str):
        raise ValueError("Timestamps must be ISO strings with timezone")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Invalid ISO timestamp") from exc
    if result.tzinfo is None:
        raise ValueError("Timestamps must include a timezone")
    return result.astimezone(timezone.utc)


def _catalog(payload):
    return {record["recording_id"]: record for record in recordings(payload)}


def _group(catalog, rid):
    identifier(rid)
    if rid not in catalog:
        raise ValueError("Ranking/feedback references a recording missing from the catalog")
    return identifier(catalog[rid].get("recording_group_id") or rid, "recording_group_id")


def temporal_split(events, records, cutoff):
    """Hold out later events, excluding groups already observed by that same user."""
    catalog = _catalog(records)
    cutoff_time = _time(cutoff)
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    ordered = []
    seen_ids = {}
    for i, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError("Feedback must be an object")
        schema_version(event.get("schema_version"), "feedback schema_version")
        if event.get("event") not in {
            "like",
            "dislike",
            "play",
            "skip",
            "impression",
            "playlist_add",
            "not_now",
        }:
            raise ValueError("Unsupported feedback event")
        rid = identifier(event.get("recording_id"))
        _group(catalog, rid)
        identifier(event.get("user_id", "local"), "user_id")
        eid = event.get("event_id")
        if eid is not None:
            identifier(eid, "event_id")
            if eid in seen_ids:
                if seen_ids[eid] != event:
                    raise ValueError("Conflicting duplicate event_id")
                continue
            seen_ids[eid] = event
        ordered.append((_time(event.get("occurred_at")), i, event))
    ordered.sort(key=lambda item: (item[0], item[1]))
    training = [event for time, _, event in ordered if time <= cutoff_time]
    known = {(e.get("user_id", "local"), _group(catalog, e["recording_id"])) for e in training}
    test, dropped = [], []
    for time, _, event in ordered:
        if time <= cutoff_time:
            continue
        key = (event.get("user_id", "local"), _group(catalog, event["recording_id"]))
        (dropped if key in known else test).append(event)
    latest = {}
    for event in test:
        if event["event"] in ("like", "dislike"):
            latest[(event.get("user_id", "local"), _group(catalog, event["recording_id"]))] = event
    heldout = {}
    for (user, _), event in latest.items():
        if event["event"] == "like":
            heldout.setdefault(user, []).append(event["recording_id"])
    return {
        "schema_version": "1.0.0",
        "cutoff": cutoff_time.isoformat().replace("+00:00", "Z"),
        "train_events": training,
        "test_events": test,
        "dropped_duplicate_group_events": dropped,
        "heldout_by_user": {user: sorted(ids) for user, ids in sorted(heldout.items())},
        "method": "per-user chronological split; test recording groups absent from that user's train",
    }


def _rank_groups(ids, catalog):
    if not isinstance(ids, list):
        raise ValueError("Ranked/relevant/training IDs must be lists")
    groups = []
    representatives = []
    seen = set()
    duplicates = 0
    for rid in ids:
        group = _group(catalog, rid)
        if group in seen:
            duplicates += 1
            continue
        seen.add(group)
        groups.append(group)
        representatives.append(rid)
    return groups, representatives, duplicates


def _diversity(ids, catalog):
    if len(ids) < 2:
        return None, "requires_at_least_two_recommendations"
    values = []
    namespace = None
    for rid in ids:
        embedding = catalog[rid].get("embedding")
        if embedding is None:
            return None, "missing_embedding"
        space, dimensions, array = vector(embedding)
        if namespace is None:
            namespace = (space, dimensions)
        if namespace != (space, dimensions):
            return None, "incompatible_embedding_spaces"
        values.append(array)
    distances = [1 - float(np.clip(a @ b, -1, 1)) for a, b in combinations(values, 2)]
    return float(np.mean(distances)), None


def _training_counts(counts, catalog):
    if counts is None:
        return None
    if not isinstance(counts, dict):
        raise ValueError("training_counts must map recording IDs to nonnegative integers")
    groups = Counter()
    for rid, count in counts.items():
        if type(count) is not int or count < 0:
            raise ValueError("Training counts must be nonnegative integers")
        groups[_group(catalog, rid)] += count
    return groups


def evaluate(runs, records, *, k=20, training_counts=None):
    """Evaluate ranked recording groups. Precision uses requested k even for short lists."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    catalog = _catalog(records)
    if isinstance(runs, dict):
        schema_version(runs.get("schema_version"), "runs schema_version")
        runs = runs.get("runs")
    if not isinstance(runs, list):
        raise ValueError("Expected a run array or runs envelope")
    counts = _training_counts(training_counts, catalog)
    eligible = {_group(catalog, rid) for rid, r in catalog.items() if r.get("available") is True}
    covered = set()
    results = []
    user_ids = set()
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("Every run must be an object")
        user = identifier(run.get("user_id", "local"), "user_id")
        if user in user_ids:
            raise ValueError("Duplicate user_id in evaluation runs")
        user_ids.add(user)
        raw_ranked = run.get("ranked_recording_ids")
        _rank_groups(raw_ranked, catalog)  # Validate the complete supplied ranking.
        relevant, _, _ = _rank_groups(run.get("relevant_recording_ids"), catalog)
        truth = set(relevant)
        leakage = "not_checked_missing_training_ids"
        if "training_recording_ids" in run:
            trained, _, _ = _rank_groups(run["training_recording_ids"], catalog)
            if truth.intersection(trained):
                raise ValueError("Held-out recording-group leakage into training")
            leakage = "checked"
        ranked, ids, hits, credited = [], [], [], set()
        duplicates = 0
        for rid in raw_ranked[:k]:
            group = _group(catalog, rid)
            if group in credited:
                duplicates += 1
                hits.append(False)
                continue
            credited.add(group)
            ranked.append(group)
            ids.append(rid)
            hits.append(group in truth)
        covered.update(set(ranked).intersection(eligible))
        dcg = sum(1 / math.log2(i + 2) for i, hit in enumerate(hits) if hit)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(truth))))
        diversity, diversity_unavailable = _diversity(ids, catalog)
        novelty = None
        if counts is not None and eligible and ranked:
            denominator = sum(counts.values()) + len({_group(catalog, rid) for rid in catalog})
            novelty = float(
                np.mean([-math.log2((counts.get(group, 0) + 1) / denominator) for group in ranked])
            )
        results.append(
            {
                "user_id": user,
                "precision_at_k": sum(hits) / k,
                "recall_at_k": sum(hits) / len(truth) if truth else None,
                "ndcg_at_k": dcg / ideal if ideal else None,
                "intra_list_diversity": diversity,
                "diversity_unavailable": diversity_unavailable,
                "novelty_bits": novelty,
                "returned": min(k, len(raw_ranked)),
                "unique_returned": len(ranked),
                "relevant_count": len(truth),
                "duplicate_recommendations_removed": duplicates,
                "leakage_check": leakage,
                "unavailable_recommendations": sum(
                    catalog[rid].get("available") is not True for rid in ids
                ),
            }
        )
    aggregate = {}
    for metric in (
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
        "intra_list_diversity",
        "novelty_bits",
    ):
        values = [r[metric] for r in results if r[metric] is not None]
        aggregate[metric] = float(np.mean(values)) if values else None
        aggregate[metric + "_evaluated_users"] = len(values)
    aggregate["catalog_coverage"] = len(covered) / len(eligible) if eligible else None
    return {
        "schema_version": "1.0.0",
        "k": k,
        "users": results,
        "aggregate": aggregate,
        "protocol": {
            "identity_unit": "known recording group",
            "precision_denominator": "requested k",
            "availability_denominator": "confirmed available groups",
            "novelty": "Laplace-smoothed training-frequency self-information"
            if counts is not None
            else None,
        },
        "limitations": ["Offline metrics do not establish real-world preference satisfaction"],
    }


def baseline(
    records, *, method, top_k=20, exclude_ids=(), seed=0, training_counts=None, embedding=None
):
    """Return a transparent random, popularity or seed-content reference ranking."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be positive")
    catalog = _catalog(records)
    excluded = {_group(catalog, rid) for rid in exclude_ids}
    available = [
        rid
        for rid in sorted(catalog)
        if catalog[rid].get("available") is True and _group(catalog, rid) not in excluded
    ]
    if method == "random":
        random.Random(seed).shuffle(available)
    elif method == "popular":
        counts = _training_counts(training_counts, catalog)
        if counts is None:
            raise ValueError("Popularity baseline requires explicit training_counts")
        available.sort(key=lambda rid: (-counts.get(_group(catalog, rid), 0), rid))
    elif method == "content":
        space, dimensions, needle = vector(embedding)
        scored = []
        for rid in available:
            if catalog[rid].get("embedding") is None:
                continue
            candidate_space, candidate_dimensions, candidate = vector(catalog[rid]["embedding"])
            if (candidate_space, candidate_dimensions) != (space, dimensions):
                raise ValueError("Content baseline contains incompatible embedding spaces")
            scored.append((float(candidate @ needle), rid))
        available = [rid for _, rid in sorted(scored, key=lambda item: (-item[0], item[1]))]
    else:
        raise ValueError("Unsupported baseline method")
    groups = set()
    ranked = []
    for rid in available:
        group = _group(catalog, rid)
        if group in groups:
            continue
        groups.add(group)
        ranked.append(rid)
        if len(ranked) == top_k:
            break
    return ranked
