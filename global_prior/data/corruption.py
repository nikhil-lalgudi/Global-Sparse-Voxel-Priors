"""Deterministic image and cached-geometry corruption suites."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence, overload

import torch
from torch import Tensor
import torch.nn.functional as F

from .scene_format import VoxelScene


@dataclass(frozen=True)
class PhotometricEffectSpec:
    """One YAML-compatible effect with an independent per-view probability."""

    type: str
    probability: float = 1.0
    parameters: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("effect probability must lie in [0, 1]")
        supported = {
            "exposure",
            "gamma",
            "white_balance",
            "contrast",
            "spatial_shadow",
            "texture_attenuation",
            "specular_overlay",
        }
        if self.type not in supported:
            raise ValueError(f"unsupported photometric effect {self.type!r}")
        object.__setattr__(self, "parameters", dict(self.parameters or {}))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PhotometricEffectSpec":
        if "type" not in value:
            raise KeyError("photometric effect is missing 'type'")
        return cls(
            type=str(value["type"]),
            probability=float(value.get("probability", 1.0)),
            parameters={
                key: parameter
                for key, parameter in value.items()
                if key not in {"type", "probability"}
            },
        )


@dataclass(frozen=True)
class PhotometricCorruptionConfig:
    severity: int = 1
    exposure: bool = True
    gamma: bool = True
    white_balance: bool = True
    contrast: bool = True
    shadow: bool = True
    texture_attenuation: bool = True
    specular: bool = True
    effect_specs: tuple[PhotometricEffectSpec, ...] | None = None

    def __post_init__(self) -> None:
        if self.severity not in (0, 1, 2, 3):
            raise ValueError("photometric corruption severity must be 0, 1, 2, or 3")
        if self.severity == 0 and self.effect_specs is None:
            object.__setattr__(self, "effect_specs", ())
        if self.effect_specs is not None:
            object.__setattr__(
                self,
                "effect_specs",
                tuple(
                    spec if isinstance(spec, PhotometricEffectSpec) else PhotometricEffectSpec.from_mapping(spec)
                    for spec in self.effect_specs
                ),
            )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PhotometricCorruptionConfig":
        """Consume the committed ``cfg/corruption/*.yaml`` dictionary schema."""

        effects = tuple(
            PhotometricEffectSpec.from_mapping(spec)
            for spec in value.get("corruptions", ())
        )
        return cls(severity=int(value.get("severity", 0)), effect_specs=effects)


@dataclass(frozen=True)
class PhotometricCorruptionRecord:
    seed: int
    severity: int
    input_shape: tuple[int, ...]
    per_view: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "photometric",
            "version": 1,
            "seed": self.seed,
            "severity": self.severity,
            "input_shape": list(self.input_shape),
            "per_view": [dict(parameters) for parameters in self.per_view],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PhotometricCorruptionRecord":
        if value.get("kind", "photometric") != "photometric" or int(value.get("version", 1)) != 1:
            raise ValueError("unsupported photometric corruption record")
        return cls(
            seed=int(value["seed"]),
            severity=int(value["severity"]),
            input_shape=tuple(int(item) for item in value["input_shape"]),
            per_view=tuple(dict(parameters) for parameters in value["per_view"]),
        )


def _rand(generator: torch.Generator, low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand((), generator=generator))


def _randint(generator: torch.Generator, low: int, high_inclusive: int) -> int:
    return int(torch.randint(low, high_inclusive + 1, (), generator=generator))


def _ellipse_parameters(
    generator: torch.Generator,
    *,
    amplitude: tuple[float, float],
    colored: bool = False,
) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "center": [_rand(generator, -0.8, 0.8), _rand(generator, -0.8, 0.8)],
        "radii": [_rand(generator, 0.18, 0.75), _rand(generator, 0.18, 0.75)],
        "angle": _rand(generator, 0.0, 2.0 * torch.pi),
        "softness": _rand(generator, 0.45, 1.25),
        "amplitude": _rand(generator, amplitude[0], amplitude[1]),
    }
    if colored:
        parameters["color"] = [_rand(generator, 0.8, 1.2) for _ in range(3)]
    return parameters


def _sample_view_parameters(
    config: PhotometricCorruptionConfig,
    generator: torch.Generator,
) -> dict[str, Any]:
    if config.effect_specs is not None:
        return _sample_explicit_view_parameters(config.effect_specs, generator)
    severity = config.severity
    scale = severity / 3.0
    parameters: dict[str, Any] = {}
    if config.exposure:
        parameters["exposure_stops"] = _rand(generator, -1.5 * scale, 1.5 * scale)
    if config.gamma:
        parameters["gamma"] = _rand(generator, 1.0 - 0.4 * scale, 1.0 + 0.8 * scale)
    if config.white_balance:
        span = 0.12 + 0.13 * scale
        parameters["white_balance"] = [_rand(generator, 1.0 - span, 1.0 + span) for _ in range(3)]
    if config.contrast:
        ranges = {1: (0.60, 0.90), 2: (0.35, 0.75), 3: (0.10, 0.60)}
        parameters["contrast"] = _rand(generator, *ranges[severity])
    if config.shadow:
        maximum = (0.20, 0.40, 0.65)[severity - 1]
        parameters["shadows"] = [
            _ellipse_parameters(generator, amplitude=(0.08, maximum))
            for _ in range(_randint(generator, 1, severity))
        ]
    if config.texture_attenuation:
        maximum = (0.35, 0.65, 0.90)[severity - 1]
        kernels = (5, 9, 15)
        regions = []
        for _ in range(_randint(generator, 1, severity)):
            region = _ellipse_parameters(generator, amplitude=(0.15, maximum))
            region["kernel_size"] = kernels[severity - 1]
            regions.append(region)
        parameters["texture_regions"] = regions
    if config.specular:
        maximum = (0.10, 0.22, 0.38)[severity - 1]
        parameters["speculars"] = [
            _ellipse_parameters(generator, amplitude=(0.03, maximum), colored=True)
            for _ in range(_randint(generator, 1, max(1, severity - 1)))
        ]
    return parameters


def _range(parameters: Mapping[str, Any], name: str) -> tuple[float, float]:
    value = parameters[name]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-value range")
    low, high = float(value[0]), float(value[1])
    if high < low:
        raise ValueError(f"{name} range must be ordered")
    return low, high


def _sample_explicit_view_parameters(
    specs: Sequence[PhotometricEffectSpec], generator: torch.Generator
) -> dict[str, Any]:
    """Sample exactly from explicit YAML probabilities and ranges."""

    output: dict[str, Any] = {"skipped_effects": []}
    for spec in specs:
        if float(torch.rand((), generator=generator)) >= spec.probability:
            output["skipped_effects"].append(spec.type)
            continue
        parameters = spec.parameters or {}
        if spec.type == "exposure":
            output["exposure_stops"] = _rand(generator, *_range(parameters, "stops"))
        elif spec.type == "gamma":
            output["gamma"] = _rand(generator, *_range(parameters, "range"))
        elif spec.type == "white_balance":
            low, high = _range(parameters, "range")
            output["white_balance"] = [_rand(generator, low, high) for _ in range(3)]
        elif spec.type == "contrast":
            output["contrast"] = _rand(generator, *_range(parameters, "range"))
        elif spec.type == "spatial_shadow":
            strength = _range(parameters, "strength")
            output["shadows"] = [_ellipse_parameters(generator, amplitude=strength)]
        elif spec.type == "texture_attenuation":
            blend = _range(parameters, "blend")
            fraction = _rand(generator, *_range(parameters, "region_fraction"))
            region = _ellipse_parameters(generator, amplitude=blend)
            # Ellipse area divided by the normalized image square area is
            # pi*rx*ry/4.  Equal radii give the requested sampled fraction.
            radius = min(1.25, max(0.05, (4.0 * fraction / torch.pi) ** 0.5))
            aspect = _rand(generator, 0.65, 1.35)
            region["radii"] = [radius * aspect, radius / aspect]
            region["region_fraction"] = fraction
            region["kernel_size"] = 9
            output["texture_regions"] = [region]
        elif spec.type == "specular_overlay":
            output["speculars"] = [
                _ellipse_parameters(
                    generator,
                    amplitude=_range(parameters, "amplitude"),
                    colored=True,
                )
            ]
    return output


def _coordinate_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    y = torch.linspace(-1, 1, height, device=device, dtype=dtype)
    x = torch.linspace(-1, 1, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return xx, yy


def _ellipse_field(xx: Tensor, yy: Tensor, parameters: Mapping[str, Any]) -> Tensor:
    center_x, center_y = (float(value) for value in parameters["center"])
    radius_x, radius_y = (max(float(value), 1e-4) for value in parameters["radii"])
    angle = float(parameters["angle"])
    cosine, sine = torch.cos(torch.tensor(angle, device=xx.device)), torch.sin(torch.tensor(angle, device=xx.device))
    dx, dy = xx - center_x, yy - center_y
    rotated_x = cosine * dx + sine * dy
    rotated_y = -sine * dx + cosine * dy
    squared = (rotated_x / radius_x).square() + (rotated_y / radius_y).square()
    softness = max(float(parameters.get("softness", 1.0)), 1e-4)
    return torch.exp(-0.5 * squared / softness)


def _apply_view(view: Tensor, parameters: Mapping[str, Any]) -> Tensor:
    result = view
    if "exposure_stops" in parameters:
        result = result * (2.0 ** float(parameters["exposure_stops"]))
    result = result.clamp(0, 1)
    if "gamma" in parameters:
        result = result.clamp_min(1e-8).pow(float(parameters["gamma"]))
    if "white_balance" in parameters:
        factors = torch.tensor(parameters["white_balance"], dtype=result.dtype, device=result.device)
        factors = factors / factors.mean().clamp_min(1e-8)
        result = result * factors[:, None, None]
    result = result.clamp(0, 1)
    if "contrast" in parameters:
        mean = result.mean(dim=(-2, -1), keepdim=True)
        result = mean + float(parameters["contrast"]) * (result - mean)
    height, width = result.shape[-2:]
    xx, yy = _coordinate_grid(height, width, result.device, result.dtype)
    for shadow in parameters.get("shadows", []):
        field = _ellipse_field(xx, yy, shadow)
        result = result * (1.0 - float(shadow["amplitude"]) * field[None])
    for region in parameters.get("texture_regions", []):
        kernel = int(region["kernel_size"])
        blurred = F.avg_pool2d(
            result.unsqueeze(0), kernel_size=kernel, stride=1, padding=kernel // 2
        ).squeeze(0)
        field = _ellipse_field(xx, yy, region).clamp(0, 1)
        blend = float(region["amplitude"]) * field[None]
        result = result * (1 - blend) + blurred * blend
    for highlight in parameters.get("speculars", []):
        field = _ellipse_field(xx, yy, highlight)
        color = torch.tensor(
            highlight.get("color", [1.0, 1.0, 1.0]), dtype=result.dtype, device=result.device
        )[:, None, None]
        result = result + float(highlight["amplitude"]) * field[None] * color
    return result.clamp(0, 1)


@overload
def apply_photometric_corruption(
    images: Tensor,
    config: PhotometricCorruptionConfig | None = None,
    *,
    seed: int = 0,
    return_record: bool = False,
) -> Tensor: ...


@overload
def apply_photometric_corruption(
    images: Tensor,
    config: PhotometricCorruptionConfig | None = None,
    *,
    seed: int = 0,
    return_record: bool = True,
) -> tuple[Tensor, PhotometricCorruptionRecord]: ...


def apply_photometric_corruption(
    images: Tensor,
    config: PhotometricCorruptionConfig | None = None,
    *,
    seed: int = 0,
    return_record: bool = False,
) -> Tensor | tuple[Tensor, PhotometricCorruptionRecord]:
    """Apply independently sampled, bounded corruptions to every image view."""

    if not isinstance(images, Tensor) or not images.is_floating_point():
        raise TypeError("images must be a floating-point tensor")
    single = images.ndim == 3
    batched = images.unsqueeze(0) if single else images
    if batched.ndim != 4 or batched.shape[1] != 3:
        raise ValueError("images must have shape [3,H,W] or [V,3,H,W]")
    if not bool(torch.isfinite(batched).all()):
        raise ValueError("images contain NaN or infinity")
    config = config or PhotometricCorruptionConfig()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    records = tuple(_sample_view_parameters(config, generator) for _ in range(batched.shape[0]))
    working = batched.to(dtype=torch.float32)
    output = torch.stack(
        [_apply_view(view, parameters) for view, parameters in zip(working, records)],
        dim=0,
    ).to(dtype=images.dtype)
    if single:
        output = output[0]
    record = PhotometricCorruptionRecord(
        seed=int(seed),
        severity=config.severity,
        input_shape=tuple(images.shape),
        per_view=records,
    )
    return (output, record) if return_record else output


def replay_photometric_corruption(images: Tensor, record: PhotometricCorruptionRecord | Mapping[str, Any]) -> Tensor:
    """Exactly replay a stored corruption manifest on matching input views."""

    if not isinstance(record, PhotometricCorruptionRecord):
        record = PhotometricCorruptionRecord.from_dict(record)
    if tuple(images.shape) != record.input_shape:
        raise ValueError(f"image shape {tuple(images.shape)} does not match record {record.input_shape}")
    single = images.ndim == 3
    batched = images.unsqueeze(0) if single else images
    if batched.shape[0] != len(record.per_view):
        raise ValueError("view count does not match corruption record")
    output = torch.stack(
        [
            _apply_view(view.to(torch.float32), parameters)
            for view, parameters in zip(batched, record.per_view)
        ],
        dim=0,
    ).to(images.dtype)
    return output[0] if single else output


@dataclass(frozen=True)
class GeometryCorruptionConfig:
    severity: int = 1
    density_noise: bool = True
    normal_perturbation: bool = True
    drop_local_neighbors: bool = True
    coarsen_branches: bool = True
    remove_appearance: bool = True
    perturb_depth_disagreement: bool = True
    incomplete_subdivision: bool = True
    density_noise_std: float | None = None
    normal_noise_degrees: float | None = None
    neighbor_drop_probability: float | None = None
    appearance_drop_probability: float | None = None
    evidence_noise_std: float | None = None

    def __post_init__(self) -> None:
        if self.severity not in (1, 2, 3):
            raise ValueError("geometry corruption severity must be 1, 2, or 3")
        for name in ("density_noise_std", "normal_noise_degrees", "evidence_noise_std"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} cannot be negative")
        for name in ("neighbor_drop_probability", "appearance_drop_probability"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "GeometryCorruptionConfig":
        """Parse the ``state_corruption`` section of training YAML."""

        enabled = bool(value.get("enabled", True))
        return cls(
            severity=int(value.get("severity", 1)),
            density_noise=enabled and float(value.get("density_noise_std", 0)) > 0,
            normal_perturbation=enabled and float(value.get("normal_noise_degrees", 0)) > 0,
            drop_local_neighbors=enabled and float(value.get("neighbor_drop_probability", 0)) > 0,
            coarsen_branches=enabled and bool(value.get("coarsen_branches", False)),
            remove_appearance=enabled and float(value.get("appearance_drop_probability", 0)) > 0,
            perturb_depth_disagreement=enabled and float(value.get("evidence_noise_std", 0)) > 0,
            incomplete_subdivision=enabled and bool(value.get("incomplete_subdivision", False)),
            density_noise_std=float(value.get("density_noise_std", 0)),
            normal_noise_degrees=float(value.get("normal_noise_degrees", 0)),
            neighbor_drop_probability=float(value.get("neighbor_drop_probability", 0)),
            appearance_drop_probability=float(value.get("appearance_drop_probability", 0)),
            evidence_noise_std=float(value.get("evidence_noise_std", 0)),
        )


@dataclass(frozen=True)
class GeometryCorruptionRecord:
    seed: int
    severity: int
    parameters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "geometry_state",
            "version": 1,
            "seed": self.seed,
            "severity": self.severity,
            "parameters": dict(self.parameters),
        }


def _random_voxel_mask(n: int, fraction: float, generator: torch.Generator, device: torch.device) -> Tensor:
    count = min(n, max(1, round(n * fraction))) if n and fraction > 0 else 0
    mask = torch.zeros(n, dtype=torch.bool)
    if count:
        mask[torch.randperm(n, generator=generator)[:count]] = True
    return mask.to(device)


@overload
def corrupt_geometry_state(
    scene: VoxelScene,
    config: GeometryCorruptionConfig | None = None,
    *,
    seed: int = 0,
    return_record: bool = False,
) -> VoxelScene: ...


@overload
def corrupt_geometry_state(
    scene: VoxelScene,
    config: GeometryCorruptionConfig | None = None,
    *,
    seed: int = 0,
    return_record: bool = True,
) -> tuple[VoxelScene, GeometryCorruptionRecord]: ...


def corrupt_geometry_state(
    scene: VoxelScene,
    config: GeometryCorruptionConfig | None = None,
    *,
    seed: int = 0,
    return_record: bool = False,
) -> VoxelScene | tuple[VoxelScene, GeometryCorruptionRecord]:
    """Corrupt cached inputs without ever modifying clean teacher targets."""

    config = config or GeometryCorruptionConfig()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    severity = config.severity
    density_std = config.density_noise_std if config.density_noise_std is not None else (0.10, 0.25, 0.50)[severity - 1]
    dropout = config.neighbor_drop_probability if config.neighbor_drop_probability is not None else (0.10, 0.25, 0.45)[severity - 1]
    selected_fraction = config.appearance_drop_probability if config.appearance_drop_probability is not None else (0.08, 0.18, 0.32)[severity - 1]
    parameters: dict[str, Any] = {}
    logits = scene.geo_grid_logits.clone()
    if config.density_noise and logits.numel():
        noise = torch.randn(logits.shape, generator=generator, dtype=torch.float32).to(logits)
        logits += noise * density_std
        parameters["density_noise_std"] = density_std

    normals = None if scene.voxel_normals is None else scene.voxel_normals.clone()
    if config.normal_perturbation and normals is not None and normals.numel():
        normal_std = (
            config.normal_noise_degrees * torch.pi / 180.0
            if config.normal_noise_degrees is not None
            else (0.08, 0.18, 0.35)[severity - 1]
        )
        perturbation = torch.randn(normals.shape, generator=generator, dtype=torch.float32).to(normals)
        normals = F.normalize(normals + normal_std * perturbation, dim=-1, eps=1e-8)
        parameters["normal_noise_std"] = normal_std

    edge_index = scene.edge_index.clone()
    edge_type = scene.resolved_edge_type().clone()
    edge_attr = scene.edge_attr.clone()
    if config.drop_local_neighbors and edge_type.numel():
        local = (edge_type == 0) | (edge_type == 4)
        random_keep = torch.rand(edge_type.shape, generator=generator).to(edge_type.device) >= dropout
        keep = ~local | random_keep
        edge_index, edge_type, edge_attr = edge_index[:, keep], edge_type[keep], edge_attr[keep]
        parameters["local_edge_dropout"] = dropout
        parameters["dropped_local_edges"] = int((~keep).sum())

    sh0, sh_summary = scene.sh0.clone(), scene.sh_summary.clone()
    appearance_mask = torch.zeros(scene.num_voxels, dtype=torch.bool, device=scene.vox_center.device)
    if config.remove_appearance and scene.num_voxels:
        appearance_mask = _random_voxel_mask(
            scene.num_voxels, selected_fraction, generator, scene.vox_center.device
        )
        sh0[appearance_mask] = 0
        sh_summary[appearance_mask] = 0
        parameters["appearance_removed_fraction"] = selected_fraction

    evidence = scene.token_evidence.clone()
    depth_columns = [
        index
        for index, name in enumerate(scene.evidence_names)
        if name in {"depth_disagreement", "depth_residual", "monocular_depth_disagreement"}
    ]
    if config.perturb_depth_disagreement and depth_columns:
        depth_std = config.evidence_noise_std if config.evidence_noise_std is not None else (0.05, 0.15, 0.30)[severity - 1]
        for column in depth_columns:
            noise = torch.randn((scene.num_voxels,), generator=generator).to(evidence) * depth_std
            evidence[:, column] += noise
        parameters["depth_noise_std"] = depth_std
        parameters["depth_columns"] = depth_columns

    # Coarsening/incomplete-subdivision is simulated in state space: affected
    # child corners receive their branch mean while octree identity is retained.
    # This creates the intended under-refined input without invalidating links.
    branch_mask = torch.zeros(scene.num_voxels, dtype=torch.bool, device=scene.vox_center.device)
    if (config.coarsen_branches or config.incomplete_subdivision) and scene.num_voxels:
        from .masking import MaskFamily, MaskingConfig, sample_structured_mask

        branch_seed = int(torch.randint(0, 2**31 - 1, (), generator=generator))
        branch = sample_structured_mask(
            scene,
            MaskingConfig(
                min_fraction=selected_fraction,
                max_fraction=selected_fraction,
                families=(MaskFamily.OCTREE_BRANCH,),
            ),
            seed=branch_seed,
        )
        branch_mask = branch.voxel_mask
        if bool(branch_mask.any()):
            keys = scene.vox_key[branch_mask].reshape(-1).long()
            mean = logits[keys].mean()
            unique_keys = torch.unique(keys)
            logits[unique_keys] = mean
        parameters["branch_seed"] = branch_seed
        parameters["coarsened_voxels"] = int(branch_mask.sum())

    metadata = dict(scene.metadata)
    metadata["geometry_corruption"] = {
        "seed": int(seed),
        "severity": severity,
        **parameters,
    }
    # Compact masks are useful to training code but remain optional metadata.
    metadata["appearance_corruption_mask"] = appearance_mask.detach().cpu()
    metadata["branch_corruption_mask"] = branch_mask.detach().cpu()
    from global_prior.graph.octree_graph import build_edge_attributes

    corrupted_corners = logits[:, 0][scene.vox_key.long()]
    rebuilt_edge_attr = build_edge_attributes(
        edge_index,
        scene.vox_center,
        scene.vox_size,
        scene.octlevel,
        normals=normals,
        corner_logits=corrupted_corners,
    )
    original_edge_width = scene.edge_attr.shape[1]
    if original_edge_width == 8:
        edge_attr = rebuilt_edge_attr
    elif original_edge_width == 7:
        # Legacy relation schema omitted log-size ratio (new column 5).
        edge_attr = torch.cat(
            (rebuilt_edge_attr[:, :5], rebuilt_edge_attr[:, 6:]), dim=-1
        )
    elif edge_index.shape[1] == 0:
        edge_attr = rebuilt_edge_attr.new_empty((0, original_edge_width))
    else:
        raise ValueError(
            f"cannot recompute unsupported edge_attr width {original_edge_width}"
        )
    corrupted = scene.replace(
        geo_grid_logits=logits,
        voxel_normals=normals,
        sh0=sh0,
        sh_summary=sh_summary,
        token_evidence=evidence,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_attr=edge_attr,
        # Surface supervision describes the clean/teacher state.  Preserve it
        # across input corruption so erased geometry remains strongly weighted.
        valid_masks=scene.valid_masks.clone(),
        metadata=metadata,
    )
    record = GeometryCorruptionRecord(int(seed), severity, parameters)
    return (corrupted, record) if return_record else corrupted


corrupt_images = apply_photometric_corruption
corrupt_voxel_scene = corrupt_geometry_state
photometric_config_from_mapping = PhotometricCorruptionConfig.from_mapping
geometry_config_from_mapping = GeometryCorruptionConfig.from_mapping
