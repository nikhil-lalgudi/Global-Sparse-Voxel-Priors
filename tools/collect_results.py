#!/usr/bin/env python3
"""Aggregate JSON training/evaluation metrics into CSV and Markdown tables."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import glob
import io
import json
import math
from pathlib import Path
import tempfile
from typing import Any


Scalar = str | int | float | bool | None
PREFERRED_COLUMNS = (
    "source",
    "record",
    "scene_id",
    "scene",
    "run_name",
    "run",
    "method",
    "iteration",
    "seed",
    "corruption",
    "severity",
)


def discover_json(inputs: Sequence[str | Path]) -> list[Path]:
    """Resolve files, recursive directories, and quoted glob expressions."""
    discovered: dict[str, Path] = {}
    for raw in inputs:
        text = str(raw)
        matches = [Path(match) for match in glob.glob(text, recursive=True)]
        if not matches:
            matches = [Path(text)]
        for match in matches:
            if match.is_dir():
                candidates = match.rglob("*.json")
            elif match.is_file():
                candidates = (match,)
            else:
                raise FileNotFoundError(match)
            for candidate in candidates:
                if candidate.suffix.lower() != ".json":
                    continue
                resolved = candidate.expanduser().resolve(strict=True)
                discovered[str(resolved)] = resolved
    return [discovered[name] for name in sorted(discovered)]


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def flatten_mapping(
    value: Mapping[str, Any],
    *,
    prefix: str = "",
    separator: str = ".",
) -> dict[str, Any]:
    """Flatten nested metric maps while preserving lists as JSON cells."""
    output: dict[str, Any] = {}
    for raw_name, item in value.items():
        name = str(raw_name)
        qualified = f"{prefix}{separator}{name}" if prefix else name
        if isinstance(item, Mapping):
            output.update(flatten_mapping(item, prefix=qualified, separator=separator))
        elif isinstance(item, (list, tuple)):
            output[qualified] = json.dumps(item, sort_keys=True, separators=(",", ":"))
        elif _is_scalar(item):
            output[qualified] = item
        else:
            output[qualified] = str(item)
    return output


def _with_source(row: Mapping[str, Any], source: Path, record: str | int) -> dict[str, Any]:
    result = dict(row)
    result["source"] = str(source)
    result["record"] = record
    return result


def records_from_payload(payload: Any, source: str | Path) -> list[dict[str, Any]]:
    """Normalize common run, eval, list, and GeoSVR result JSON layouts."""
    source = Path(source)
    if isinstance(payload, list):
        rows = []
        for index, item in enumerate(payload):
            if not isinstance(item, Mapping):
                raise TypeError(f"{source}: list item {index} is not a JSON object")
            rows.append(_with_source(flatten_mapping(item), source, index))
        return rows
    if not isinstance(payload, Mapping):
        raise TypeError(f"{source}: JSON root must be an object or list of objects")

    # Explicit record containers produced by experiment runners.
    for container_name in ("records", "runs", "evaluations"):
        container = payload.get(container_name)
        if isinstance(container, list):
            metadata = flatten_mapping(
                {key: value for key, value in payload.items() if key != container_name}
            )
            rows = []
            for index, item in enumerate(container):
                if not isinstance(item, Mapping):
                    raise TypeError(f"{source}: {container_name}[{index}] is not an object")
                rows.append(
                    _with_source(
                        {**metadata, **flatten_mapping(item)},
                        source,
                        index,
                    )
                )
            return rows

    # Canonical run layout: metadata next to a dedicated metrics mapping.
    metrics = payload.get("metrics")
    if isinstance(metrics, Mapping):
        metadata = flatten_mapping({key: value for key, value in payload.items() if key != "metrics"})
        return [_with_source({**metadata, **flatten_mapping(metrics)}, source, 0)]

    # Some evaluators wrap a list/map in a top-level results key.
    results = payload.get("results")
    if isinstance(results, list):
        metadata = flatten_mapping({key: value for key, value in payload.items() if key != "results"})
        rows = []
        for index, item in enumerate(results):
            if not isinstance(item, Mapping):
                raise TypeError(f"{source}: results[{index}] is not an object")
            rows.append(_with_source({**metadata, **flatten_mapping(item)}, source, index))
        return rows
    if isinstance(results, Mapping):
        metadata = flatten_mapping({key: value for key, value in payload.items() if key != "results"})
        rows = []
        for name, item in sorted(results.items(), key=lambda pair: str(pair[0])):
            if not isinstance(item, Mapping):
                raise TypeError(f"{source}: result {name!r} is not an object")
            rows.append(
                _with_source(
                    {**metadata, "method": str(name), **flatten_mapping(item)},
                    source,
                    str(name),
                )
            )
        return rows

    # Upstream GeoSVR results.json is {method: {SSIM, PSNR, ...}}.
    if payload and all(isinstance(item, Mapping) for item in payload.values()):
        rows = []
        for name, item in sorted(payload.items(), key=lambda pair: str(pair[0])):
            rows.append(
                _with_source(
                    {"method": str(name), **flatten_mapping(item)},
                    source,
                    str(name),
                )
            )
        return rows

    return [_with_source(flatten_mapping(payload), source, 0)]


def load_records(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    discovered = discover_json(paths)
    if not discovered:
        raise FileNotFoundError("no JSON result files were found")
    for path in discovered:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        rows.extend(records_from_payload(payload, path))
    return rows


def table_columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    union = {str(name) for row in rows for name in row}
    leading = [name for name in PREFERRED_COLUMNS if name in union]
    return leading + sorted(union - set(leading))


def format_cell(value: Any, missing: str = "NA") -> str:
    if value is None:
        return missing
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return format(value, ".10g")
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def csv_text(
    rows: Sequence[Mapping[str, Any]],
    *,
    columns: Sequence[str] | None = None,
    missing: str = "NA",
) -> str:
    columns = list(columns or table_columns(rows))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: format_cell(row.get(name), missing) for name in columns})
    return stream.getvalue()


def _markdown_cell(value: Any, missing: str) -> str:
    text = format_cell(value, missing).replace("\\", "\\\\")
    return text.replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>")


def markdown_text(
    rows: Sequence[Mapping[str, Any]],
    *,
    columns: Sequence[str] | None = None,
    missing: str = "NA",
) -> str:
    columns = list(columns or table_columns(rows))
    if not columns:
        return "_No metric records found._\n"
    lines = [
        "| " + " | ".join(_markdown_cell(name, missing) for name in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_markdown_cell(row.get(name), missing) for name in columns)
            + " |"
        )
    return "\n".join(lines) + "\n"


def _atomic_text(text: str, destination: Path, *, overwrite: bool) -> None:
    if destination.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {destination}; pass --overwrite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="JSON files, directories, or glob expressions")
    parser.add_argument("--csv", type=Path, dest="csv_path", default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    parser.add_argument("--missing", default="NA", help="Explicit missing-value marker")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_records(args.inputs)
    columns = table_columns(rows)
    csv_output = csv_text(rows, columns=columns, missing=args.missing)
    markdown_output = markdown_text(rows, columns=columns, missing=args.missing)
    if args.csv_path is not None:
        _atomic_text(csv_output, args.csv_path, overwrite=args.overwrite)
        print(f"wrote {len(rows)} rows: {args.csv_path}")
    if args.markdown is not None:
        _atomic_text(markdown_output, args.markdown, overwrite=args.overwrite)
        print(f"wrote {len(rows)} rows: {args.markdown}")
    if args.csv_path is None and args.markdown is None:
        print(markdown_output, end="")


if __name__ == "__main__":
    main()
