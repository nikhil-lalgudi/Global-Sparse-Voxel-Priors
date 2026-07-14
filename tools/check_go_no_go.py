#!/usr/bin/env python3
"""Evaluate the project evidence against every Section 26 go/no-go gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from global_prior.go_no_go import assess_go_no_go
from global_prior.utils import atomic_json_dump


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="JSON mapping of measured evidence")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--require",
        choices=("july16", "july18", "july20", "full_paper"),
        default=None,
        help="Exit nonzero unless this gate passes",
    )
    args = parser.parse_args()
    with args.evidence.open("r", encoding="utf-8") as handle:
        evidence = json.load(handle)
    if not isinstance(evidence, dict):
        raise TypeError("Evidence JSON root must be an object")
    assessments = assess_go_no_go(evidence)
    payload = {name: assessment.to_dict() for name, assessment in assessments.items()}
    for name, assessment in assessments.items():
        print(f"{name}: {assessment.status.upper()}")
        for criterion in assessment.criteria:
            print(f"  [{criterion.status:7}] {criterion.name} — {criterion.evidence}")
    if args.output is not None:
        atomic_json_dump(payload, args.output)
    if args.require is not None and assessments[args.require].status != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
