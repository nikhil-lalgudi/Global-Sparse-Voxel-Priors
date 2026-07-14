# Third-party notices

## GeoSVR and SVRaster

The renderer/backbone files imported from
<https://github.com/Fictionarry/GeoSVR> at commit
`44bf7e74471e4cbeb2a11a7f86870208a2861bd1` are distributed under the included
`LICENSE`, the NVIDIA Source Code License for SVRaster. Use is limited to
non-commercial research or evaluation. Copyright and attribution notices in
those files are retained.

This fork modifies or extends these upstream files:

- `train.py`
- `eval.py`
- `src/config.py`
- `src/sparse_voxel_model.py`
- `src/sparse_voxel_gears/adaptive.py`
- `src/sparse_voxel_gears/properties.py`

Those derivative files remain subject to the included NVIDIA SVRaster license.
The complete upstream provenance is recorded in `UPSTREAM_GEOSVR.md`.

## Gaussian Splatting / INRIA

Portions inherited by GeoSVR originate from the INRIA Gaussian Splatting
implementation and are subject to the additional research-only terms in
`LICENSE_inria.md`. That file is preserved unmodified.

## Dataset evaluation scripts

Files under `scripts/eval_dtu_vanilla/` and `scripts/tnt_eval_vanilla/` retain
their original per-file copyright and license notices. Consult those files and
dataset terms before redistributing benchmark data or results.

## New global-prior code

The `global_prior/`, `cfg/global_prior/`, `cfg/corruption/`, `tools/`, and
`tests/` additions are designed as a separable research layer that calls the
GeoSVR interfaces by name. Distribution of the combined repository is governed
by all applicable included research-only terms; no commercial-use permission is
asserted by this project.
