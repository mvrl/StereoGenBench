# Testing

Last run locally on 2026-11-15 with Python 3.11.

- 123 tests passed, including 12 subtests, with none skipped. The real-scene
  test used one released AssetsvilleTown scene and checked RGB, uint16 metric
  depth, frame alignment and camera pose.
- FID and FVD summary CSV/JSON/Markdown files were byte-identical to the original
  release for empty and nonempty fixtures (12 output comparisons).
- Shared Unreal environment parsing matched the original functions in 33 cases.
- 250 Python files parsed successfully; all 14 unified CLI commands accepted
  `--help`; all 69 shell/scheduler files passed `bash -n`.
- Synthetic-video tests exercised RGB/mask MP4 encoding, replacement of a
  corrupt prior output, and preservation of an existing output on invalid input.

## Run the checks

```bash
python -m pip install -e ".[test]"
export STEREOGENBENCH_REAL_SCENE=/path/to/a/released/scene
python -m pytest -q
```

## Coverage

The checks above are CPU-only. Unreal rendering, baseline GPU inference,
learned metrics and M2SVid training need external model environments and
assets, and were last run from the original sources. Reproducing historical
results requires the corresponding frozen manifests, predictions, checkpoints
and original source hashes.

## Changes from the original sources

- Combined the separate source trees under generation, evaluation, baselines,
  analysis and transfer workflows, with one command index and root test setup.
- Consolidated repeated launcher settings, metric grouping/CSV helpers,
  FID/FVD summary code, file hashing, PyAV imports, and transfer video encoding.
- Removed superseded evaluator copies.
- Replaced cluster-specific adapter defaults with configurable workspace paths.
- Moved the historical scheduler recipes to `cluster/legacy/`.
- Fixed MP4 temporary-file encoding by setting the container format to MP4.
- Updated stale paired-metric fixtures to include required prediction hashes.
- Reworded docstrings and the scope notes that scripts write to reports and
  JSON outputs.
