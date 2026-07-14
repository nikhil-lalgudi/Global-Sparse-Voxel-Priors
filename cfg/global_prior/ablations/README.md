# Section 23 ablation matrix

The YAML files in this directory are overlays. Pass the base configuration
first and the ablation second so the variant name and output path are recorded
in the resolved run manifest.

| ID | Configuration |
|---|---|
| A0 | GeoSVR using `cfg/dtu/base.yaml` + `cfg/dtu/geosvr.yaml` |
| A1 | `cfg/global_prior/train_local.yaml` |
| A2 | `train_mvp.yaml` + `a2_global_no_gate.yaml` |
| A3 | `train_mvp.yaml` + `a3_global_gate.yaml` |
| A4 | `train_mvp.yaml` + `a4_structured_masks.yaml` |
| A5 | `train_mvp.yaml` + `a5_invariance.yaml` |
| A6 | `train_mvp.yaml` + `a6_uncertainty.yaml` |
| A7 | A6 checkpoint integrated with `a7_no_voxel_dropout.yaml` |

For example:

```bash
python -m global_prior.train_prior \
  --config cfg/global_prior/train_mvp.yaml \
  --config cfg/global_prior/ablations/a4_structured_masks.yaml
```

A7 is a reconstruction-side overlay:

```bash
python train.py \
  --cfg_files cfg/dtu/base.yaml cfg/dtu/geosvr.yaml \
    cfg/global_prior/integrate_dtu.yaml \
    cfg/global_prior/ablations/a7_no_voxel_dropout.yaml \
  --source_path "$DTU/scan24" \
  --model_path outputs/ablations/a7/scan24
```

The optional B4 sparse-CNN baseline is deliberately excluded until a stable
sparse-convolution dependency is selected, as allowed by Section 22.2.
