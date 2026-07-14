# Upstream GeoSVR provenance

This repository is a research fork of the official GeoSVR implementation:

- repository: <https://github.com/Fictionarry/GeoSVR>
- imported branch: `main`
- imported commit: `44bf7e74471e4cbeb2a11a7f86870208a2861bd1`
- import date: 2026-07-13
- local read-only remote: `geosvr-upstream`

The pristine import is recorded in commit `ee806dd`. The upstream `.gitignore`
was not imported because this fork already had a stricter union ignore file;
all other upstream tracked files were imported byte-for-byte at the pinned
revision. Later commits identify this fork's derivative modifications.

To inspect upstream differences without changing the worktree:

```bash
git fetch geosvr-upstream
git diff 44bf7e74471e4cbeb2a11a7f86870208a2861bd1 -- \
  train.py eval.py src cuda mesh_extract scripts
```

Do not update the upstream pin during an experiment series. Any update must use
a separate commit, rerun the baseline, and record the new revision in every run
manifest.
