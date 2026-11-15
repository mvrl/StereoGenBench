# Cleanup validation

Validated locally on 2026-11-15 with Python 3.11.

- **123 tests passed**, including 12 subtests. The real-scene test used one
  released AssetsvilleTown scene and checked RGB, uint16 metric depth, frame
  alignment and camera pose. No tests were skipped in that run.
- FID and FVD summary CSV/JSON/Markdown files were byte-identical to the original
  release for empty and nonempty fixtures (12 output comparisons).
- Shared Unreal environment parsing matched the original functions in 33 cases.
- 250 Python files parsed successfully; all 14 unified CLI commands accepted
  `--help`; all 69 shell/scheduler files passed `bash -n`.
- Synthetic-video tests exercised RGB/mask MP4 encoding, replacement of a
  corrupt prior output, and preservation of an existing output on invalid input.

## Changes

- Combined the separate source trees under generation, evaluation, baselines,
  rebuttal and transfer workflows; added one command index and root test setup.
- Consolidated repeated launcher settings, metric grouping/CSV helpers,
  FID/FVD summary code, file hashing, PyAV imports, and transfer video encoding.
- Removed superseded evaluator copies from the publication tree and shortened
  repetitive descriptions and operational comments.
- Replaced cluster-specific adapter defaults with configurable workspace paths.
- Separated historical scheduler recipes from normal Python entrypoints.
- Fixed MP4 temporary-file encoding by explicitly selecting the MP4 container.
- Updated stale paired-metric fixtures to include required prediction hashes.

## Limits

This was a source recovery and repository cleanup, not a new benchmark run.
Unreal rendering, baseline GPU inference, learned-metric quality, M2SVid training
and the final transfer checkpoint were not validated end to end. External model
environments and assets still need to be installed. Historical result
reproduction requires the corresponding frozen manifests, predictions,
checkpoints and original source hashes.

To repeat the checks:

```bash
python -m pip install -e ".[test]"
export STEREOGENBENCH_REAL_SCENE=/path/to/a/released/scene
python -m pytest -q
```
