# Recommendation Evaluation

Reproducible offline recommendation checks for [Resonance Commons](https://github.com/resonance-commons). Version 0.1.0 provides chronological splits, known-duplicate protection, ranking metrics and transparent random/popularity/content baselines. It never requests accounts, audio or hosted inference.

```sh
uv sync --locked --dev
uv run --locked recommendation-evaluation split --events examples/events.jsonl \
  --recordings examples/recordings.json --cutoff 2026-01-02T23:59:59Z
uv run --locked recommendation-evaluation evaluate --runs examples/runs.json \
  --catalog examples/recordings.json --top-k 2 --training-counts examples/counts.json
uv run --locked recommendation-evaluation baseline --method random \
  --catalog examples/recordings.json --seed 0 --top-k 3
```

```python
from recommendation_evaluation import temporal_split, evaluate, baseline

split = temporal_split(events, recordings, "2026-01-02T23:59:59Z")
metrics = evaluate(runs, recordings, k=20, training_counts=None)
reference_ids = baseline(recordings, method="random", seed=0, top_k=20)
```

Python 3.12+ and NumPy are required. Inputs follow [contract 1.0.0](docs/contracts.md), with no sibling imports. Recordings are an array or recordings envelope. Events are a list (CLI JSONL) with timezone-aware timestamps. A split uses `<= cutoff` for training and later events for test; it removes later groups already observed by the **same user**, and reports those removed events. `recording_group_id` identifies a known duplicate/reissue group, falling back to `recording_id`. `heldout_by_user` contains later explicit likes, respecting subsequent explicit dislikes. Neutral `not_now`, impressions and uncontextualized skips do not create positive truth.

Evaluation runs are an array or `{"runs": [...]}`. A runs envelope requires `schema_version` major 1; incompatible future majors are rejected and additive minor versions are accepted. Each run has a unique `user_id`, `ranked_recording_ids`, `relevant_recording_ids`, and optional `training_recording_ids`. All IDs must exist in the supplied catalog. When training IDs are supplied, any held-out/training group overlap is rejected. Without them the result explicitly says the leakage check was not performed. These safeguards require truthful group mappings; metadata alone does not prove recording identity.

Metrics preserve missing information:

- Precision@k divides by requested k, including for short lists. Recall and nDCG are null for users with no held-out positives; evaluated-user counts accompany aggregates.
- A duplicate group consumes its original ranking slot and receives no second credit. Recommendations beyond the original top k cannot be pulled forward to improve the score.
- Catalog coverage divides distinct recommended available groups by all confirmed-available catalog groups. Unavailable recommendations are reported separately.
- Intra-list diversity is mean pairwise `1-cosine` in one compatible embedding space. Missing/incompatible vectors or fewer than two items yield null with a reason; invalid vectors fail validation.
- Novelty is null unless explicit nonnegative integer training counts are provided. With counts it is Laplace-smoothed training-frequency self-information in bits over catalog groups, not personal satisfaction.

`baseline --method popular` requires `--training-counts`; `--method content` requires `--vector`. Baselines respect confirmed availability, `--exclude-id` (repeatable) and known duplicate groups. Random uses an explicit seed. These are reference methods, not performance claims.

All commands optionally write `--output FILE` atomically without overwriting files or symlinks; ordinary-file overwrite requires `--force`. JSON is finite, stdout machine-readable and errors exit 2 on stderr. See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for checks. The example fixtures are generated and prove software behavior only.

Code is **AGPL-3.0-or-later**, examples CC0-1.0. Initial implementation is AI-assisted. Offline/synthetic metrics cannot establish real-world recommendation quality; independent held-out human listening feedback remains necessary.

Input envelopes/records require an explicit compatible `schema_version` (major 1); additive minor versions and unknown optional fields are tolerated. Malformed or future-major data is rejected before use.

See [initial verification evidence](docs/validation.md) for the exact local checks and their limits.
