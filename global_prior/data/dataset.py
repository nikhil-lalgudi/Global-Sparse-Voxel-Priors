"""Lazy, deterministic dataset for cached variable-size voxel scenes."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from pathlib import Path
from typing import Callable, Iterable, Sequence

from torch.utils.data import Dataset

from .collate import VoxelPriorSample, make_voxel_prior_sample, voxel_prior_collate
from .corruption import GeometryCorruptionConfig, corrupt_geometry_state
from .masking import MaskingConfig, sample_structured_mask
from .normalization import SceneNormalizationStats, SceneNormalizer, fit_normalization_stats
from .scene_format import VoxelScene


SceneSource = str | Path | VoxelScene


def discover_scene_files(sources: Iterable[str | Path], *, recursive: bool = True) -> list[Path]:
    """Resolve files/directories to a stable, duplicate-free scene file list."""

    files: set[Path] = set()
    for source_value in sources:
        source = Path(source_value).expanduser()
        if source.is_file():
            if source.suffix.lower() not in {".pt", ".pth"}:
                raise ValueError(f"unsupported scene extension: {source}")
            files.add(source.resolve())
        elif source.is_dir():
            iterator = source.rglob("*") if recursive else source.glob("*")
            files.update(
                path.resolve()
                for path in iterator
                if path.is_file() and path.suffix.lower() in {".pt", ".pth"}
            )
        else:
            raise FileNotFoundError(source)
    return sorted(files, key=lambda path: path.as_posix())


def _deterministic_seed(base_seed: int, epoch: int, index: int, scene_id: str) -> int:
    payload = f"{base_seed}:{epoch}:{index}:{scene_id}".encode("utf8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF


def _bernoulli_from_seed(seed: int, probability: float, salt: str) -> bool:
    if probability <= 0:
        return False
    if probability >= 1:
        return True
    digest = hashlib.blake2b(f"{seed}:{salt}".encode(), digest_size=8).digest()
    uniform = int.from_bytes(digest, "little") / float(2**64 - 1)
    return uniform < probability


class VoxelSceneDataset(Dataset[VoxelPriorSample]):
    """Load scenes lazily and apply epoch-stable corruption/masking.

    The sample seed depends only on ``(seed, epoch, index, scene_id)`` and not on
    worker order.  Thus multi-worker data loading is reproducible without
    mutating global PyTorch or Python random state.
    """

    def __init__(
        self,
        sources: Sequence[SceneSource],
        *,
        normalizer: SceneNormalizer | SceneNormalizationStats | Callable[[VoxelScene], VoxelScene] | None = None,
        masking_config: MaskingConfig | None = None,
        geometry_corruption: GeometryCorruptionConfig | None = None,
        masking_probability: float = 1.0,
        geometry_corruption_probability: float = 1.0,
        seed: int = 0,
        cache_size: int = 0,
        recursive: bool = True,
        require_targets: bool = False,
        append_validity_masks: bool = True,
        append_mask_indicators: bool = True,
        fixed_augmentations: bool = False,
    ) -> None:
        if not sources:
            raise ValueError("VoxelSceneDataset requires at least one source")
        if not 0 <= masking_probability <= 1:
            raise ValueError("masking_probability must lie in [0, 1]")
        if not 0 <= geometry_corruption_probability <= 1:
            raise ValueError("geometry_corruption_probability must lie in [0, 1]")
        if cache_size < 0:
            raise ValueError("cache_size cannot be negative")
        memory_scenes = [source for source in sources if isinstance(source, VoxelScene)]
        path_sources = [source for source in sources if not isinstance(source, VoxelScene)]
        paths = discover_scene_files(path_sources, recursive=recursive) if path_sources else []
        self._sources: list[VoxelScene | Path] = [*memory_scenes, *paths]
        if not self._sources:
            raise ValueError("no .pt/.pth voxel scenes were found")
        if isinstance(normalizer, SceneNormalizationStats):
            normalizer = SceneNormalizer(normalizer)
        self.normalizer = normalizer
        self.masking_config = masking_config
        self.geometry_corruption = geometry_corruption
        self.masking_probability = float(masking_probability)
        self.geometry_corruption_probability = float(geometry_corruption_probability)
        self.seed = int(seed)
        self.cache_size = int(cache_size)
        self.require_targets = bool(require_targets)
        self.append_validity_masks = bool(append_validity_masks)
        self.append_mask_indicators = bool(append_mask_indicators)
        self.fixed_augmentations = bool(fixed_augmentations)
        self.epoch = 0
        self._cache: OrderedDict[int, VoxelScene] = OrderedDict()

    def __len__(self) -> int:
        return len(self._sources)

    @property
    def sources(self) -> tuple[VoxelScene | Path, ...]:
        return tuple(self._sources)

    @property
    def collate_fn(self):
        return voxel_prior_collate

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch cannot be negative")
        self.epoch = int(epoch)

    def _load_uncached(self, index: int) -> VoxelScene:
        source = self._sources[index]
        scene = source if isinstance(source, VoxelScene) else VoxelScene.load(source)
        scene.validate()
        if self.require_targets and scene.target_geo_grid_logits is None:
            raise ValueError(
                f"scene {scene.scene_id!r} has no shared-grid target required by the prior loss"
            )
        return scene

    def load_raw(self, index: int) -> VoxelScene:
        """Load a validated unaugmented scene, with optional small LRU caching."""

        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index in self._cache:
            scene = self._cache.pop(index)
            self._cache[index] = scene
            return scene
        scene = self._load_uncached(index)
        if self.cache_size:
            self._cache[index] = scene
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return scene

    def __getitem__(self, index: int) -> VoxelPriorSample:
        scene = self.load_raw(index)
        augmentation_epoch = 0 if self.fixed_augmentations else self.epoch
        sample_seed = _deterministic_seed(
            self.seed, augmentation_epoch, index, scene.scene_id
        )
        if self.geometry_corruption is not None and _bernoulli_from_seed(
            sample_seed, self.geometry_corruption_probability, "geometry"
        ):
            scene = corrupt_geometry_state(
                scene, self.geometry_corruption, seed=sample_seed ^ 0x31A5_93D7
            )
        if self.normalizer is not None:
            scene = self.normalizer(scene)
        structured_mask = None
        if self.masking_config is not None and _bernoulli_from_seed(
            sample_seed, self.masking_probability, "masking"
        ):
            structured_mask = sample_structured_mask(
                scene, self.masking_config, seed=sample_seed ^ 0x6C8E_9CF5
            )
        return make_voxel_prior_sample(
            scene,
            structured_mask=structured_mask,
            append_validity_masks=self.append_validity_masks,
            append_mask_indicators=self.append_mask_indicators,
        )

    def manifest(self) -> list[dict[str, str | int]]:
        """Return stable source metadata suitable for run manifests."""

        result: list[dict[str, str | int]] = []
        for index, source in enumerate(self._sources):
            if isinstance(source, VoxelScene):
                result.append(
                    {
                        "index": index,
                        "scene_id": source.scene_id,
                        "iteration": source.iteration,
                        "source": "memory",
                    }
                )
            else:
                result.append({"index": index, "source": str(source)})
        return result


VoxelScenePairDataset = VoxelSceneDataset
VoxelPriorDataset = VoxelSceneDataset
VoxelPairDataset = VoxelSceneDataset


def fit_dataset_normalizer(sources: Sequence[SceneSource]) -> SceneNormalizer:
    """Fit train-only statistics from files or already loaded scenes."""

    dataset = VoxelSceneDataset(sources, cache_size=0)
    scenes = [dataset.load_raw(index) for index in range(len(dataset))]
    return SceneNormalizer(fit_normalization_stats(scenes))
