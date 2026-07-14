"""Evaluate a prior checkpoint on cached sparse-voxel scenes.

CLI contract::

    python -m global_prior.evaluate_prior --config CFG [--override key=value]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

from torch.utils.data import Dataset

from .checkpoint import LoadedPrior, load_prior_checkpoint
from .baselines import NoPriorBaseline, ParentAveragingBaseline
from .config import ExperimentConfig, load_config
from .train_prior import (
    _construct_dataset,
    _discover_files,
    _normalizer_for_files,
    _resolve_data_api,
    _schema_from_batch,
    build_prior_loss,
    evaluate_loader,
    make_loader,
    _normalization_density_scale,
    precision_policy,
    split_paired_batch,
)
from .utils import RunManifest, atomic_json_dump, resolve_device, seed_everything, sha256_file


def _checkpoint_path(config: ExperimentConfig, explicit: str | Path | None) -> Path:
    value = explicit or config.global_prior.checkpoint or config.training.resume
    if value is None:
        raise ValueError(
            "no evaluation checkpoint configured; pass --checkpoint or set "
            "global_prior.checkpoint"
        )
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"evaluation checkpoint does not exist: {path}")
    return path


def _validate_schema(bundle: LoadedPrior, batch: Any) -> None:
    input_dim, feature_names, _, _, _, _ = _schema_from_batch(batch)
    expected_dim = int(bundle.payload["schema"]["input_dim"])
    if input_dim != expected_dim:
        raise ValueError(
            f"evaluation feature width {input_dim} does not match checkpoint width {expected_dim}"
        )
    if bundle.feature_names and feature_names != bundle.feature_names:
        mismatch = next(
            (
                index
                for index, (actual, expected) in enumerate(
                    zip(feature_names, bundle.feature_names)
                )
                if actual != expected
            ),
            None,
        )
        detail = f"; first mismatch at column {mismatch}" if mismatch is not None else ""
        raise ValueError(f"evaluation feature ordering differs from checkpoint{detail}")


def run_evaluation(
    config: ExperimentConfig,
    *,
    checkpoint: str | Path | None = None,
    dataset: Dataset[Any] | None = None,
    collate_fn: Any | None = None,
    output_path: str | Path | None = None,
    command: Sequence[str] | None = None,
    baseline: str | None = None,
    allow_legacy_pickle: bool = False,
) -> dict[str, float]:
    seed_everything(config.training.seed, config.training.deterministic)
    device = resolve_device(config.training.device)
    if baseline not in {None, "no_prior", "parent_averaging"}:
        raise ValueError("baseline must be 'no_prior' or 'parent_averaging'")
    configured_checkpoint = (
        checkpoint or config.global_prior.checkpoint or config.training.resume
    )
    source = (
        _checkpoint_path(config, checkpoint)
        if baseline is None or configured_checkpoint is not None
        else None
    )
    bundle = (
        None
        if source is None
        else load_prior_checkpoint(
            source,
            device=device,
            for_inference=True,
            allow_legacy_pickle=allow_legacy_pickle,
        )
    )
    model = (
        NoPriorBaseline()
        if baseline == "no_prior"
        else ParentAveragingBaseline()
        if baseline == "parent_averaging"
        else bundle.model
    )
    model.to(device).eval()
    evaluation_stats = (
        bundle.normalizer.stats
        if bundle is not None and bundle.normalizer is not None
        else None
    )
    normalization_source = "checkpoint" if evaluation_stats is not None else "none"
    if dataset is None:
        dataset_type, native_collate, dataset_module = _resolve_data_api()
        files = _discover_files(config.training.val_dirs)
        if bundle is not None and bundle.normalizer is None:
            raise ValueError(
                "checkpoint has no normalization statistics; evaluation cannot safely normalize raw scenes"
            )
        normalizer = bundle.normalizer if bundle is not None else None
        if baseline is not None and normalizer is None:
            train_files = _discover_files(config.training.train_dirs)
            normalizer, evaluation_stats = _normalizer_for_files(
                dataset_module, train_files
            )
            normalization_source = "fitted_from_training_split"
        dataset = _construct_dataset(
            dataset_type,
            files,
            normalizer=normalizer,
            config=config,
            training=False,
        )
        collate_fn = native_collate
    if len(dataset) == 0:
        raise ValueError("evaluation dataset contains no samples")
    if collate_fn is None:
        collate_fn = lambda values: values[0] if len(values) == 1 else values
    loader = make_loader(dataset, config=config, collate_fn=collate_fn, training=False)
    try:
        inspection, _ = split_paired_batch(next(iter(loader)))
    except StopIteration as error:
        raise ValueError("evaluation dataset produced no batches") from error
    if bundle is not None:
        _validate_schema(bundle, inspection)

    policy = precision_policy(config.training.precision, device)
    metrics = evaluate_loader(
        model,
        loader,
        build_prior_loss(config),
        device=device,
        precision=policy,
        gate_tau=config.loss.gate_tau,
        density_scale=_normalization_density_scale(evaluation_stats),
    )
    destination = Path(output_path) if output_path is not None else Path(config.training.output_dir) / "evaluation.json"
    payload = {
        "checkpoint": str(source.resolve()) if source is not None else None,
        "checkpoint_sha256": sha256_file(source) if source is not None else None,
        "baseline": baseline,
        "metric_density_units": "raw_geosvr_logit",
        "normalization_source": normalization_source,
        "num_samples": len(dataset),
        "metrics": metrics,
        "feature_names": list(bundle.feature_names) if bundle is not None else [],
        "evidence_names": list(bundle.evidence_names) if bundle is not None else [],
        "mask_names": list(bundle.mask_names) if bundle is not None else [],
    }
    atomic_json_dump(payload, destination)
    RunManifest.create(
        name=f"{config.name}_evaluation",
        seed=config.training.seed,
        config=config.to_dict(),
        command=list(command or sys.argv),
        device=device,
        metadata={
            "checkpoint": str(source.resolve()) if source is not None else None,
            "checkpoint_sha256": payload["checkpoint_sha256"],
            "num_samples": len(dataset),
        },
    ).write(destination.with_name("evaluation_manifest.json"))
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True, help="YAML experiment config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="validated dotted configuration override",
    )
    parser.add_argument("--checkpoint", help="checkpoint path; overrides config")
    parser.add_argument(
        "--baseline",
        choices=("no_prior", "parent_averaging"),
        help="Evaluate a non-learned B0/B1 baseline without a prior checkpoint",
    )
    parser.add_argument("--output", help="evaluation JSON destination")
    parser.add_argument(
        "--allow-legacy-pickle",
        action="store_true",
        help="Allow Python pickle only for a trusted legacy prior checkpoint",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    config = load_config(arguments.config, arguments.override)
    metrics = run_evaluation(
        config,
        checkpoint=arguments.checkpoint,
        output_path=arguments.output,
        baseline=arguments.baseline,
        command=[sys.executable, "-m", "global_prior.evaluate_prior", *(argv or sys.argv[1:])],
        allow_legacy_pickle=arguments.allow_legacy_pickle,
    )
    for name, value in sorted(metrics.items()):
        print(f"{name}: {value:.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
