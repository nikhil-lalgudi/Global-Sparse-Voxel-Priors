"""Machine-readable implementation of the Section 26 research gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class Criterion:
    name: str
    status: str
    evidence: str

    def __post_init__(self) -> None:
        if self.status not in {"pass", "fail", "unknown"}:
            raise ValueError(f"Invalid criterion status: {self.status}")


@dataclass(frozen=True)
class GateAssessment:
    name: str
    criteria: tuple[Criterion, ...]
    policy: str = "all"

    @property
    def status(self) -> str:
        statuses = [criterion.status for criterion in self.criteria]
        if self.policy == "all":
            if "fail" in statuses:
                return "fail"
            return "pass" if statuses and all(value == "pass" for value in statuses) else "unknown"
        if self.policy == "any":
            if "pass" in statuses:
                return "pass"
            return "fail" if statuses and all(value == "fail" for value in statuses) else "unknown"
        if self.policy == "most":
            known = [value for value in statuses if value != "unknown"]
            if not known:
                return "unknown"
            passed = known.count("pass")
            threshold = (len(statuses) // 2) + 1
            if passed >= threshold:
                return "pass"
            if passed + statuses.count("unknown") < threshold:
                return "fail"
            return "unknown"
        raise ValueError(f"Unknown policy: {self.policy}")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["status"] = self.status
        return result


@dataclass(frozen=True)
class PivotAssessment:
    """Section 26.5 conditions where ``pass`` means a pivot trigger fired."""

    criteria: tuple[Criterion, ...]

    @property
    def decision(self) -> str:
        statuses = [criterion.status for criterion in self.criteria]
        if "pass" in statuses:
            return "pivot"
        if statuses and all(status == "fail" for status in statuses):
            return "continue"
        return "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": "Section 26.5 pivot conditions",
            "criteria": [asdict(criterion) for criterion in self.criteria],
            "decision": self.decision,
        }


def _boolean(evidence: Mapping[str, Any], key: str, label: str) -> Criterion:
    value = evidence.get(key)
    if value is None:
        return Criterion(label, "unknown", f"missing evidence key: {key}")
    return Criterion(label, "pass" if bool(value) else "fail", f"{key}={value!r}")


def _at_least(evidence: Mapping[str, Any], key: str, threshold: float, label: str) -> Criterion:
    value = evidence.get(key)
    if value is None:
        return Criterion(label, "unknown", f"missing evidence key: {key}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return Criterion(label, "fail", f"{key} is not numeric: {value!r}")
    return Criterion(label, "pass" if number >= threshold else "fail", f"{key}={number:g}")


def _at_most(evidence: Mapping[str, Any], key: str, threshold: float, label: str) -> Criterion:
    value = evidence.get(key)
    if value is None:
        return Criterion(label, "unknown", f"missing evidence key: {key}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return Criterion(label, "fail", f"{key} is not numeric: {value!r}")
    return Criterion(label, "pass" if number <= threshold else "fail", f"{key}={number:g}")


def _above(evidence: Mapping[str, Any], key: str, threshold: float, label: str) -> Criterion:
    value = evidence.get(key)
    if value is None:
        return Criterion(label, "unknown", f"missing evidence key: {key}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return Criterion(label, "fail", f"{key} is not numeric: {value!r}")
    return Criterion(label, "pass" if number > threshold else "fail", f"{key}={number:g}")


def _trigger_if_false(evidence: Mapping[str, Any], key: str, label: str) -> Criterion:
    value = evidence.get(key)
    if value is None:
        return Criterion(label, "unknown", f"missing evidence key: {key}")
    return Criterion(label, "pass" if not bool(value) else "fail", f"{key}={value!r}")


def assess_go_no_go(evidence: Mapping[str, Any]) -> dict[str, GateAssessment]:
    """Assess every explicit Section 26 threshold without inventing results."""

    july16 = GateAssessment(
        "July 16 foundation",
        (
            _boolean(evidence, "geosvr_reproduced_one_scene", "GeoSVR reproduces on one scene"),
            _boolean(evidence, "voxel_states_exported", "Voxel states export successfully"),
            _boolean(evidence, "shared_grid_aggregation_correct", "Shared-grid aggregation is correct"),
            _boolean(evidence, "one_scene_overfit_succeeds", "One-scene masked overfit succeeds"),
        ),
    )
    july18 = GateAssessment(
        "July 18 global-prior decision",
        (
            _boolean(evidence, "global_beats_local_heldout_masks", "Global beats local on held-out masks"),
            _boolean(evidence, "capacity_matched", "Gain is not explained by parameter count"),
            _boolean(evidence, "inference_fits_memory", "Inference fits memory"),
            _boolean(evidence, "renderer_stable_after_correction", "Correction keeps renderer stable"),
        ),
    )
    july20 = GateAssessment(
        "July 20 abstract decision",
        (
            _at_least(evidence, "clean_improved_scene_count", 3, "Clean reconstruction improves on three scenes"),
            _boolean(evidence, "corruption_robustness_consistent", "Corruption robustness improves consistently"),
            _boolean(
                evidence,
                "ambiguous_regions_improve_with_clean_preserved",
                "Ambiguous regions improve while clean performance is preserved",
            ),
        ),
        policy="any",
    )
    full = GateAssessment(
        "Full-paper threshold",
        (
            _boolean(evidence, "positive_mean_geometry", "Positive mean result on DTU or TnT"),
            _boolean(evidence, "robustness_gain", "Clear low-texture or illumination gain"),
            _boolean(evidence, "local_global_ablation", "Local-versus-global ablation complete"),
            _boolean(evidence, "gating_ablation", "Gating ablation complete"),
            _at_most(evidence, "runtime_overhead_fraction", 0.20, "Runtime overhead is at most 20%"),
            _boolean(evidence, "rendering_quality_preserved", "No major rendering degradation"),
            _boolean(evidence, "heldout_scene_generalization", "Held-out-scene generalization shown"),
            _at_least(evidence, "strong_qualitative_example_count", 2, "At least two strong qualitative examples"),
            _boolean(evidence, "deterministic_scripts_and_seeds", "Deterministic scripts and seeds recorded"),
        ),
        policy="most",
    )
    return {"july16": july16, "july18": july18, "july20": july20, "full_paper": full}


def assess_pivot_conditions(evidence: Mapping[str, Any]) -> PivotAssessment:
    """Evaluate the five explicit Section 26.5 simplification triggers."""

    return PivotAssessment(
        (
            _above(
                evidence,
                "exporter_integration_days",
                3.0,
                "Exporter or renderer integration exceeds three days",
            ),
            _trigger_if_false(
                evidence,
                "global_beats_local_heldout_masks",
                "Global model does not beat the local baseline",
            ),
            _boolean(
                evidence,
                "corrections_consistently_oversmooth",
                "Corrections consistently oversmooth geometry",
            ),
            _trigger_if_false(
                evidence,
                "heldout_scene_generalization",
                "Cross-scene generalization fails",
            ),
            _boolean(
                evidence,
                "prior_inference_too_expensive",
                "Prior inference is too expensive",
            ),
        )
    )
