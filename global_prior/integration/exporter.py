"""Export an internally consistent GeoSVR checkpoint to :class:`VoxelScene`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from global_prior.data.scene_format import VoxelScene
from global_prior.graph.octree_graph import build_octree_graph

from .evidence import DEFAULT_EVIDENCE_FIELDS, EvidenceBuffer
from .octree_codec import (
    ancestor_paths,
    build_grid_point_links,
    decode_octpath,
    normalized_centers_and_sizes,
    parent_paths,
)


VALID_MASK_NAMES = (
    "has_normal",
    "has_depth_prior",
    "has_multiview",
    "has_visibility",
    "is_surface_candidate",
    "is_inside_bound",
)


def load_geosvr_checkpoint_cpu(path: str | Path) -> SimpleNamespace:
    """Load an unquantized upstream GeoSVR model checkpoint without CUDA.

    Upstream checkpoints omit derived voxel centers and shared-grid links.  The
    function reconstructs both with :mod:`octree_codec`, matching
    ``SparseVoxelModel.load`` while avoiding its hard-coded CUDA imports.
    """

    source = Path(path)
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(source, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise TypeError(f"GeoSVR checkpoint {source} must contain a mapping")
    required = {
        "scene_center",
        "scene_extent",
        "octpath",
        "octlevel",
        "_geo_grid_pts",
        "_sh0",
        "_shs",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"GeoSVR checkpoint is missing fields: {', '.join(missing)}")
    if bool(payload.get("quantized", False)):
        raise ValueError("Quantized GeoSVR checkpoints are unsuitable as prior-training targets")
    octpath = payload["octpath"].reshape(-1, 1).long()
    octlevel = payload["octlevel"].reshape(-1, 1).long()
    grid_pts_key, vox_key = build_grid_point_links(octpath, octlevel)
    normalized_center, relative_size = normalized_centers_and_sizes(octpath, octlevel)
    scene_center = payload["scene_center"].reshape(3).float()
    scene_extent = payload["scene_extent"].reshape(-1)[0].float().abs()
    vox_center = scene_center + normalized_center * scene_extent
    vox_size = relative_size * scene_extent
    logits = payload["_geo_grid_pts"]
    if logits.shape[0] != grid_pts_key.shape[0]:
        raise ValueError(
            "Reconstructed grid key count differs from checkpoint logits; "
            "check MAX_NUM_LEVELS and checkpoint integrity"
        )
    return SimpleNamespace(
        scene_center=scene_center,
        scene_extent=scene_extent,
        inside_extent=payload.get("inside_extent", scene_extent),
        octpath=octpath,
        octlevel=octlevel,
        vox_center=vox_center,
        vox_size=vox_size,
        grid_pts_key=grid_pts_key,
        vox_key=vox_key,
        _geo_grid_pts=logits.reshape(-1, 1),
        _sh0=payload["_sh0"],
        _shs=payload["_shs"],
        subdiv_meta=torch.zeros(octpath.shape[0], 1),
        signature=(source.stat().st_mtime_ns, source.stat().st_size),
        checkpoint_path=str(source),
    )


def _tensor_attr(model: Any, *names: str, required: bool = True) -> torch.Tensor | None:
    for name in names:
        if hasattr(model, name):
            value = getattr(model, name)
            if torch.is_tensor(value):
                return value
    if required:
        raise AttributeError(f"Model does not expose any of the required fields: {names}")
    return None


def _signature_token(signature: Any) -> Any:
    if torch.is_tensor(signature):
        return (tuple(signature.shape), signature.detach().cpu().contiguous().numpy().tobytes())
    if isinstance(signature, (tuple, list)):
        return tuple(_signature_token(item) for item in signature)
    if isinstance(signature, dict):
        return tuple(sorted((key, _signature_token(value)) for key, value in signature.items()))
    return signature


def _identity_keys(octpath: torch.Tensor, octlevel: torch.Tensor) -> torch.Tensor:
    return torch.cat([octpath.reshape(-1, 1).long(), octlevel.reshape(-1, 1).long()], dim=1)


def analytic_center_geometry(
    corner_logits: torch.Tensor, voxel_size: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute activated center density and analytic center normal.

    GeoSVR's corners follow ``000,001,010,011,100,101,110,111``.  At the
    trilinear cell center, each derivative is the mean difference between its
    positive and negative faces divided by the full voxel edge length.
    """

    if corner_logits.ndim != 2 or corner_logits.shape[1] != 8:
        raise ValueError("corner_logits must have shape [N, 8]")
    size = voxel_size.reshape(-1, 1).to(corner_logits).clamp_min(1e-12)
    dx = (corner_logits[:, 4:8].mean(1, keepdim=True) - corner_logits[:, 0:4].mean(1, keepdim=True)) / size
    dy = (
        corner_logits[:, [2, 3, 6, 7]].mean(1, keepdim=True)
        - corner_logits[:, [0, 1, 4, 5]].mean(1, keepdim=True)
    ) / size
    dz = (
        corner_logits[:, [1, 3, 5, 7]].mean(1, keepdim=True)
        - corner_logits[:, [0, 2, 4, 6]].mean(1, keepdim=True)
    ) / size
    gradient = torch.cat([dx, dy, dz], dim=-1)
    normal = -F.normalize(gradient, dim=-1, eps=1e-8)
    center_logits = corner_logits.mean(dim=-1, keepdim=True)
    # CPU-safe copy of GeoSVR's exp_linear_11 activation.  Importing the
    # upstream activation module would import the CUDA rasterizer at module load.
    center_density = torch.where(
        center_logits > 1.1,
        center_logits,
        torch.exp(0.909090909091 * center_logits - 0.904689820196),
    )
    return center_density, normal


def summarize_sh(shs: torch.Tensor | None, num_voxels: int, reference: torch.Tensor) -> torch.Tensor:
    """Compress higher-order SH into overall/channel norms and variance."""

    if shs is None or shs.numel() == 0:
        return torch.zeros(num_voxels, 8, device=reference.device, dtype=reference.dtype)
    shs = shs.to(reference)
    if shs.ndim == 2:
        shs = shs.reshape(num_voxels, -1, 3) if shs.shape[1] % 3 == 0 else shs[:, :, None]
    if shs.ndim != 3 or shs.shape[0] != num_voxels:
        raise ValueError("_shs must have shape [N, coefficients, channels]")
    if shs.shape[-1] == 1:
        shs = shs.expand(-1, -1, 3)
    overall_norm = torch.linalg.vector_norm(shs.reshape(num_voxels, -1), dim=-1, keepdim=True)
    channel_norm = torch.linalg.vector_norm(shs, dim=1)
    channel_variance = shs.var(dim=1, unbiased=False)
    view_dependence = channel_norm.mean(dim=-1, keepdim=True)
    return torch.cat([overall_norm, channel_norm, channel_variance, view_dependence], dim=-1)


def _hierarchy_maps(
    octpath: torch.Tensor, octlevel: torch.Tensor, coarse_level_offset: int
) -> tuple[torch.Tensor, torch.Tensor]:
    paths = octpath.reshape(-1).long()
    levels = octlevel.reshape(-1).long()
    device = paths.device
    active = {
        (int(path), int(level)): index
        for index, (path, level) in enumerate(zip(paths.cpu().tolist(), levels.cpu().tolist()))
    }
    p_path, p_level = parent_paths(paths, levels)
    parent = torch.full((paths.numel(),), -1, dtype=torch.long, device=device)
    for index, (path, level) in enumerate(
        zip(p_path.reshape(-1).cpu().tolist(), p_level.reshape(-1).cpu().tolist())
    ):
        parent[index] = active.get((int(path), int(level)), -1)

    a_path, a_level = ancestor_paths(paths, levels, coarse_level_offset)
    ancestor_identities = list(
        zip(a_path.reshape(-1).cpu().tolist(), a_level.reshape(-1).cpu().tolist())
    )
    unique: dict[tuple[int, int], int] = {}
    coarse = torch.empty(paths.numel(), dtype=torch.long, device=device)
    for index, identity in enumerate(ancestor_identities):
        normalized = (int(identity[0]), int(identity[1]))
        if normalized not in unique:
            unique[normalized] = len(unique)
        coarse[index] = unique[normalized]
    return parent, coarse


def _fallback_graph(
    octpath: torch.Tensor,
    octlevel: torch.Tensor,
    centers: torch.Tensor,
    sizes: torch.Tensor,
    normals: torch.Tensor,
    center_density: torch.Tensor,
    parent_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build required spatial, sibling, and active parent/child typed edges."""

    device = centers.device
    coords = decode_octpath(octpath, octlevel).cpu()
    levels = octlevel.reshape(-1).cpu().tolist()
    parents = parent_index.cpu().tolist()
    spatial_lookup = {
        (int(level), int(x), int(y), int(z)): index
        for index, (level, (x, y, z)) in enumerate(zip(levels, coords.tolist()))
    }
    edge_set: set[tuple[int, int, int]] = set()
    directions = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    for source, (level, coordinate) in enumerate(zip(levels, coords.tolist())):
        x, y, z = (int(v) for v in coordinate)
        for dx, dy, dz in directions:
            target = spatial_lookup.get((int(level), x + dx, y + dy, z + dz))
            if target is not None:
                edge_set.add((source, target, 0))

    sibling_groups: dict[tuple[int, int], list[int]] = {}
    p_path, p_level = parent_paths(octpath, octlevel)
    for index, identity in enumerate(zip(p_path.reshape(-1).cpu().tolist(), p_level.reshape(-1).cpu().tolist())):
        sibling_groups.setdefault((int(identity[0]), int(identity[1])), []).append(index)
    for siblings in sibling_groups.values():
        if len(siblings) <= 1:
            continue
        for source in siblings:
            for target in siblings:
                if source != target:
                    edge_set.add((source, target, 1))

    for child, parent in enumerate(parents):
        if parent >= 0:
            edge_set.add((child, int(parent), 2))
            edge_set.add((int(parent), child, 3))

    ordered = sorted(edge_set)
    if not ordered:
        return (
            torch.empty(2, 0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, 7, dtype=centers.dtype, device=device),
        )
    source = torch.tensor([edge[0] for edge in ordered], dtype=torch.long, device=device)
    target = torch.tensor([edge[1] for edge in ordered], dtype=torch.long, device=device)
    edge_type = torch.tensor([edge[2] for edge in ordered], dtype=torch.long, device=device)
    relative_position = (centers[target] - centers[source]) / sizes[source].clamp_min(1e-12)
    level_difference = (octlevel.reshape(-1)[target] - octlevel.reshape(-1)[source]).to(centers)[:, None]
    log_size_ratio = torch.log(sizes[target].clamp_min(1e-12) / sizes[source].clamp_min(1e-12))
    normal_cosine = (normals[source] * normals[target]).sum(dim=-1, keepdim=True)
    density_difference = center_density[target] - center_density[source]
    edge_attr = torch.cat(
        [relative_position, level_difference, log_size_ratio, normal_cosine, density_difference],
        dim=-1,
    )
    return torch.stack([source, target]), edge_type, edge_attr


@dataclass
class VoxelStateExporter:
    coarse_level_offset: int = 3
    evidence: EvidenceBuffer | None = None
    require_stable_layout: bool = True

    def __post_init__(self) -> None:
        if self.coarse_level_offset < 0:
            raise ValueError("coarse_level_offset must be non-negative")

    def from_model(
        self,
        model: Any,
        *,
        scene_id: str,
        iteration: int,
        target_geo_grid_logits: torch.Tensor | None = None,
        target_grid_mask: torch.Tensor | None = None,
        target_normals: torch.Tensor | None = None,
        metadata: Mapping[str, Any] | None = None,
        detach_to_cpu: bool = True,
    ) -> VoxelScene:
        """Capture a model only when its adaptive layout is internally stable."""

        signature_before = _signature_token(getattr(model, "signature", None))
        octpath = _tensor_attr(model, "octpath").reshape(-1, 1)
        octlevel = _tensor_attr(model, "octlevel").reshape(-1, 1)
        num_voxels = int(octpath.shape[0])
        if octlevel.shape[0] != num_voxels:
            raise ValueError("octpath and octlevel disagree on active voxel count")

        grid_logits = _tensor_attr(model, "_geo_grid_pts", "geo_grid_logits").reshape(-1, 1)
        grid_keys = _tensor_attr(model, "grid_pts_key", required=False)
        vox_key = _tensor_attr(model, "vox_key", required=False)
        if grid_keys is None or vox_key is None:
            reconstructed_keys, reconstructed_links = build_grid_point_links(octpath, octlevel)
            grid_keys = reconstructed_keys
            vox_key = reconstructed_links
        grid_keys = grid_keys.long()
        vox_key = vox_key.long()
        if grid_keys.shape[0] != grid_logits.shape[0]:
            raise ValueError(
                "Grid-key count does not match geometry logits; the checkpoint may be mid-layout mutation"
            )

        centers = _tensor_attr(model, "vox_center", required=False)
        sizes = _tensor_attr(model, "vox_size", required=False)
        if centers is None or sizes is None:
            normalized_center, normalized_size = normalized_centers_and_sizes(octpath, octlevel)
            scene_center_raw = _tensor_attr(model, "scene_center", required=False)
            scene_center = (
                scene_center_raw.reshape(3).to(normalized_center)
                if scene_center_raw is not None
                else torch.zeros(3, device=normalized_center.device)
            )
            extent_raw = _tensor_attr(model, "scene_extent", "inside_extent", required=False)
            scene_extent = (
                extent_raw.reshape(-1)[0].abs().to(normalized_center)
                if extent_raw is not None
                else torch.tensor(1.0, device=normalized_center.device)
            )
            centers = scene_center + normalized_center * scene_extent
            sizes = normalized_size * scene_extent
        else:
            centers = centers.reshape(num_voxels, 3)
            sizes = sizes.reshape(num_voxels, 1)
            scene_center_raw = _tensor_attr(model, "scene_center", required=False)
            scene_center = (
                scene_center_raw.reshape(3).to(centers)
                if scene_center_raw is not None
                else centers.amin(0).add(centers.amax(0)).mul(0.5)
            )
            extent_raw = _tensor_attr(model, "scene_extent", "inside_extent", required=False)
            scene_extent = (
                extent_raw.reshape(-1)[0].abs().to(centers)
                if extent_raw is not None
                else (centers - scene_center).abs().amax().clamp_min(1e-6)
            )

        corner_logits = grid_logits[vox_key].squeeze(-1)
        center_density, analytic_normal = analytic_center_geometry(corner_logits, sizes)
        sh0 = _tensor_attr(model, "_sh0", "sh0", required=False)
        if sh0 is None:
            sh0 = torch.zeros(num_voxels, 3, device=centers.device, dtype=centers.dtype)
        sh0 = sh0.reshape(num_voxels, 3).to(centers)
        shs = _tensor_attr(model, "_shs", "shs", required=False)
        sh_summary = summarize_sh(shs, num_voxels, sh0)

        identity = _identity_keys(octpath, octlevel)
        if self.evidence is None:
            self.evidence = EvidenceBuffer()
            self.evidence.initialize(identity, signature=signature_before, device=identity.device)
        elif self.evidence.keys is None:
            self.evidence.initialize(identity, signature=signature_before, device=identity.device)
        elif self.evidence.keys.shape != identity.shape or not torch.equal(
            self.evidence.keys.to(identity.device), identity
        ):
            parent_index_for_transfer, _ = _hierarchy_maps(
                octpath, octlevel, self.coarse_level_offset
            )
            self.evidence.on_layout_change(
                identity,
                parent_index=parent_index_for_transfer,
                signature=signature_before,
            )
        token_evidence = self.evidence.tensor().to(centers)
        evidence_valid = self.evidence.validity_tensor().to(centers.device)

        _, coarse_index = _hierarchy_maps(
            octpath, octlevel, self.coarse_level_offset
        )
        graph = build_octree_graph(
            octpath,
            octlevel,
            centers,
            sizes,
            normals=analytic_normal,
            corner_logits=corner_logits,
            # Same-level KNN is quadratic within large adaptive levels. Face
            # neighbors are the deadline-safe MVP; KNN and structural matches
            # remain explicit opt-ins in build_octree_graph.
            knn_k=0,
            include_structural=False,
        )
        parent_index = graph.parent_index
        edge_index, edge_type, edge_attr = graph.edge_index, graph.edge_type, graph.edge_attr

        evidence_name_to_index = {name: index for index, name in enumerate(self.evidence.fields)}
        def evidence_has(name: str) -> torch.Tensor:
            index = evidence_name_to_index.get(name)
            if index is None:
                return torch.zeros(num_voxels, 1, dtype=torch.bool, device=centers.device)
            return evidence_valid[:, index : index + 1]

        # GeoSVR density is positive, so a signed zero crossing is not a valid
        # surface indicator. Prefer observed rendering weight and otherwise use
        # a conservative alpha proxy based on density times cell length.
        max_w_index = evidence_name_to_index.get("max_w")
        alpha_proxy = 1.0 - torch.exp(-center_density * sizes)
        if max_w_index is not None:
            observed_weight = token_evidence[:, max_w_index : max_w_index + 1]
            has_weight = evidence_valid[:, max_w_index : max_w_index + 1]
            surface_candidate = torch.where(has_weight, observed_weight > 1e-3, alpha_proxy > 1e-3)
        else:
            surface_candidate = alpha_proxy > 1e-3
        inside_bound = _tensor_attr(model, "inside_mask", "inside_bound", required=False)
        if inside_bound is None or inside_bound.numel() != num_voxels:
            inside_extent = _tensor_attr(model, "inside_extent", required=False)
            if inside_extent is None:
                inside_bound_mask = torch.ones(
                    num_voxels, 1, dtype=torch.bool, device=centers.device
                )
            else:
                half_extent = 0.5 * inside_extent.reshape(-1).to(centers)
                if half_extent.numel() == 1:
                    half_extent = half_extent.expand(3)
                elif half_extent.numel() != 3:
                    raise ValueError("inside_extent must be scalar or have three values")
                inside_bound_mask = (
                    (centers > scene_center.reshape(3) - half_extent)
                    & (centers < scene_center.reshape(3) + half_extent)
                ).all(dim=-1, keepdim=True)
        else:
            inside_bound_mask = inside_bound.reshape(num_voxels, 1).to(dtype=torch.bool)
        evidence_mask_names = tuple(
            f"has_evidence_{name}" for name in self.evidence.fields
        )
        valid_masks = torch.cat(
            [
                evidence_valid,
                torch.isfinite(analytic_normal).all(-1, keepdim=True)
                & (torch.linalg.vector_norm(analytic_normal, dim=-1, keepdim=True) > 1e-8),
                evidence_has("depth_residual"),
                evidence_has("multiview_reprojection_error"),
                evidence_has("visibility_count"),
                surface_candidate,
                inside_bound_mask,
            ],
            dim=-1,
        )

        signature_after = _signature_token(getattr(model, "signature", None))
        if self.require_stable_layout and signature_before != signature_after:
            raise RuntimeError("GeoSVR layout changed during export; retry after adaptive update completes")

        payload: dict[str, Any] = dict(
            scene_id=scene_id,
            iteration=int(iteration),
            scene_center=scene_center.reshape(3).float(),
            scene_extent=scene_extent.reshape(1).float().clamp_min(1e-6),
            octpath=octpath.long(),
            octlevel=octlevel.long(),
            vox_center=centers.float(),
            vox_size=sizes.float().clamp_min(1e-12),
            vox_key=vox_key.long(),
            grid_pts_key=grid_keys.long(),
            geo_grid_logits=grid_logits.float(),
            sh0=sh0.float(),
            sh_summary=sh_summary.float(),
            token_evidence=token_evidence.float(),
            valid_masks=valid_masks,
            parent_index=parent_index.long(),
            coarse_ancestor_index=coarse_index.long(),
            edge_index=edge_index.long(),
            edge_attr=edge_attr.float(),
            target_geo_grid_logits=(
                target_geo_grid_logits.reshape(-1, 1).float()
                if target_geo_grid_logits is not None
                else None
            ),
            target_grid_mask=(
                target_grid_mask.reshape(-1, 1).bool()
                if target_grid_mask is not None
                else None
            ),
            target_normals=(target_normals.float() if target_normals is not None else None),
            voxel_normals=analytic_normal.float(),
            edge_type=edge_type.long(),
            evidence_names=tuple(self.evidence.fields),
            mask_names=evidence_mask_names + VALID_MASK_NAMES,
            metadata={
                "exporter": "global_prior.integration.VoxelStateExporter",
                "coarse_level_offset": self.coarse_level_offset,
                "center_density_mean": float(center_density.mean().detach().cpu()) if num_voxels else 0.0,
                **dict(metadata or {}),
            },
        )
        if detach_to_cpu:
            payload = {
                key: value.detach().cpu() if torch.is_tensor(value) else value
                for key, value in payload.items()
            }
        return VoxelScene(**payload)

    def export(
        self,
        model: Any,
        path: str,
        **kwargs: Any,
    ) -> VoxelScene:
        scene = self.from_model(model, **kwargs)
        scene.save(path)
        return scene

    def from_geosvr_checkpoint(
        self,
        checkpoint: str | Path,
        *,
        scene_id: str,
        iteration: int | None = None,
        target_geo_grid_logits: torch.Tensor | None = None,
        target_grid_mask: torch.Tensor | None = None,
        target_normals: torch.Tensor | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> VoxelScene:
        source = Path(checkpoint)
        if iteration is None:
            match = re.search(r"iter(\d+)_model", source.name)
            if match is None:
                raise ValueError("iteration is required when it cannot be inferred from checkpoint name")
            iteration = int(match.group(1))
        model = load_geosvr_checkpoint_cpu(source)
        return self.from_model(
            model,
            scene_id=scene_id,
            iteration=iteration,
            target_geo_grid_logits=target_geo_grid_logits,
            target_grid_mask=target_grid_mask,
            target_normals=target_normals,
            metadata={"source_checkpoint": str(source), **dict(metadata or {})},
            detach_to_cpu=True,
        )
