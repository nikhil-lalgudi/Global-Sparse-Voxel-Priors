# Implementation status through Section 26

Status date: 2026-07-13. This document distinguishes implemented software from
benchmark claims. Generated datasets, CUDA reconstructions, metrics, figures,
and tables are intentionally not represented as completed until their source
artifacts exist.

| Sections | Status | Concrete implementation |
|---|---|---|
| 1–5 | Implemented design | The research thesis, scope, GeoSVR boundary, and two-loop system are reflected in the separable `global_prior` package and frozen runtime adapter. |
| 6 | Implemented | Canonical geometry, appearance, structure, evidence, position, validity, and mask features; scene normalization; versioned CPU-safe scene schema. |
| 7 | Implemented | Typed local message passing, fine-to-coarse aggregation, bounded coarse transformer, context broadcast, density/gate/uncertainty/optional-normal heads. |
| 8 | Implemented | Seven structured mask families, appearance corruptions, and geometry-state corruption that emulates under-refinement while preserving identity links and recomputing relation features. |
| 9 | Partly data-dependent | Intermediate/converged GeoSVR teacher alignment is implemented. Ground-truth scan and hybrid target import remain optional future data adapters. |
| 10 | Implemented required losses | Shared-grid, surface weighting, normal, correction, gate, heteroscedastic uncertainty, and invariance losses are composed and tested. The contrastive loss is an optional stretch item. |
| 11–12 | Implemented required modes | Mode A correction, Mode B regularization, optimizer-state damping, adaptive-layout invalidation, and configured ambiguity fusion are implemented. Mode C remains an explicit stretch goal. |
| 13–15 | Implemented | Scheduled exporter, evidence validity/sidecars, octree identity, typed graph, parent/coarse maps, model API, and shared-grid aggregation. |
| 16–17 | Implemented | Proposed source/config/tool/test layout is present; GeoSVR config, model helpers, training hooks, adaptive callbacks, properties, and ambiguous-region evaluation were added. |
| 18 | Ready for data | File discovery, train/validation scene-disjointness, cached intermediate samples, and scene batching are implemented. DTU/TnT/Mip-NeRF 360 data are not checked in. |
| 19–20 | Implemented command surface | Deterministic training, resume, manifests, checkpoints, evaluation, export, target building, integration, and corruption CLIs are available. GPU-duration targets require measured runs. |
| 21 | Implemented metric plumbing | Prior diagnostics, deterministic ambiguity-mask generation and evaluation, robustness metadata, timing, parameter memory, and result collection are implemented. Geometry/rendering benchmark executables still require their datasets and CUDA dependencies. |
| 22–23 | Implemented required baselines/configs | B0 no prior, B1 parent averaging, B2 MLP, B3 local graph, B5–B7 variants, and the A0–A7 command/config matrix are present. Optional B4 sparse CNN is deferred as permitted by the plan. |
| 24–25 | Ready for results | Gate/correction PLY and plot tools plus deterministic CSV/Markdown table collection exist. The six figures and six tables remain ungenerated because there are no measured benchmark outputs yet. |
| 26 | Implemented decision machinery | All July 16/18/20/full-paper gates and five pivot triggers are machine-readable. Unknown evidence remains `unknown`; the tool never invents a pass. |

## Verification

Run the CPU implementation checks:

```bash
python -m pytest -q
```

Validate the Section 26 evidence file:

```bash
python tools/check_go_no_go.py \
  --evidence experiments/manifests/go_no_go_evidence.example.json \
  --output experiments/results/go_no_go.json
```

The example evidence currently records only deterministic implementation facts.
GeoSVR reproduction, one-scene overfit, cross-scene comparisons, reconstruction
stability, CUDA memory, corruption robustness, qualitative examples, and runtime
overhead remain unknown until measured.

## Evidence coverage caveat

GeoSVR currently produces `max_w`, minimum sampling interval, visibility count,
subdivision priority, and layout-change evidence. Evidence fields that the
renderer does not expose—such as per-voxel photometric residual variance, depth
residual, and NCC summaries—remain explicitly invalid through per-field masks;
they are never silently treated as observed zeros.

## Deferred optional/stretch work

- Ground-truth scan and scan/teacher hybrid target adapters (Section 9 options).
- Feature-conditioned renderer Mode C (Section 11.3 stretch goal).
- Sparse-convolution B4 baseline (Section 22.2, only if stable).
- Fine-token sampling/subtree batching for scenes that exceed available memory;
  coarse global attention is bounded, but the local branch still consumes all
  exported fine tokens.

These do not change the status of the implemented MVP, but they must be reported
as limitations in any experimental write-up.
