"""Offline evaluation commands; no user data leaves the local process."""

import argparse
import sys

from ._common import read_events, read_json, write_json
from .evaluation import baseline, evaluate, temporal_split


def main():
    parser = argparse.ArgumentParser(
        description="Reproducible offline music recommendation evaluation"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split")
    split.add_argument("--events", required=True)
    split.add_argument("--recordings", required=True)
    split.add_argument("--cutoff", required=True)
    metrics = commands.add_parser("evaluate")
    metrics.add_argument("--runs", required=True)
    metrics.add_argument("--catalog", required=True)
    metrics.add_argument("--training-counts")
    metrics.add_argument("--top-k", type=int, default=20)
    reference = commands.add_parser("baseline")
    reference.add_argument("--catalog", required=True)
    reference.add_argument("--method", required=True, choices=["random", "popular", "content"])
    reference.add_argument("--training-counts")
    reference.add_argument("--vector")
    reference.add_argument("--top-k", type=int, default=20)
    reference.add_argument("--exclude-id", action="append", default=[])
    reference.add_argument("--seed", type=int, default=0)
    for command in (split, metrics, reference):
        command.add_argument("--output", "-o")
        command.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "split":
            result = temporal_split(
                read_events(args.events), read_json(args.recordings), args.cutoff
            )
        elif args.command == "evaluate":
            result = evaluate(
                read_json(args.runs),
                read_json(args.catalog),
                k=args.top_k,
                training_counts=read_json(args.training_counts) if args.training_counts else None,
            )
        else:
            result = {
                "schema_version": "1.0.0",
                "method": args.method,
                "ranked_recording_ids": baseline(
                    read_json(args.catalog),
                    method=args.method,
                    top_k=args.top_k,
                    exclude_ids=args.exclude_id,
                    seed=args.seed,
                    training_counts=read_json(args.training_counts)
                    if args.training_counts
                    else None,
                    embedding=read_json(args.vector) if args.vector else None,
                ),
            }
        write_json(result, args.output, force=args.force)
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        print(f"recommendation-evaluation: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
