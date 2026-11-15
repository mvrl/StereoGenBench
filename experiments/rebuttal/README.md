# Server-side rebuttal analysis helpers

These scripts prepare and analyze the experiments that most directly answer
the StereoGenBench meta-review. They do not run a generation model and do not
turn metadata into scientific evidence by themselves.

## Build a paired wrapper-input manifest

For the compact 22-scene protocol:

```text
python prepare_paired_manifest.py \
  --candidate-csv ../../results/current_release_audit/same_scene_four_bin_candidate_protocol.csv \
  --dataset-root F:/Stereo_dataset \
  --output-csv ../../results/server_ready/paired_baseline_22scene_manifest.csv \
  --summary-json ../../results/server_ready/paired_baseline_22scene_manifest.summary.json \
  --check-files
```

For the stronger all-candidate protocol, use
`seen_uniform_cam0_pair_candidates.csv` and explicitly supply
`--analysis-frames 40` (or `20,40`). The current release contains 281 scenes
and 833 cam00-to-target pairs at no more than 150 cm. Frame 40 alone therefore
requires 833 inferences per method; frames 20 and 40 require 1,666.

The generated 26-column CSV is a frame-level **wrapper-input manifest**. It
records the source/target RGB and depth paths, `baseline_m`, `fx_px`, and
calibration metadata for each `sample_id`. It is not directly compatible with
the current 27-column video evaluator, which locates one generated MP4 per
video sample and ignores `frame_index`.

`--check-files` verifies path existence plus the baseline-pair and intrinsics
metadata used to construct each row. It does not decode every video, prove an
81-frame count, decode depth, or produce ground-truth disparity. Each method
wrapper should write exactly one prediction for every `sample_id`; preserve the
frozen CSV and its SHA-256 on the server.

## Score frame-level PNG predictions

The implemented rebuttal contract writes one lossless prediction to:

```text
<prediction-root>/<sample_id>.png
```

Score it against the exact target frame with:

```text
python score_frame_predictions.py \
  --manifest ../../results/server_ready/paired_baseline_all_frame40_manifest.csv \
  --dataset-root /path/to/Stereo_dataset \
  --prediction-root /path/to/predictions/GenStereo \
  --method GenStereo \
  --variant official_native \
  --metrics psnr ssim \
  --score-width 832 \
  --score-height 480 \
  --output-csv metrics_genstereo.csv \
  --failure-csv failures_genstereo.csv \
  --summary-json metrics_genstereo.summary.json
```

The scorer decodes the manifest's exact target `frame_index`, resizes prediction
and target with bicubic interpolation to the declared scoring grid, exports the
native and scoring shapes, and writes the tidy schema needed by both analyzers.
It is strict: every missing/unreadable prediction or target frame is recorded
in the failure CSV and causes a nonzero exit. PSNR/SSIM use
`stereogenbench-eval-v2`; LPIPS is available as a lazy optional metric when its
frozen package, weights, net, and device are supplied on the server.

A local real-data smoke test decoded frame 40 from the frozen manifest,
scored an `832x480` PNG against its `1280x1280` target at the common grid, and
completed with one scored row and zero failures. This validates the I/O
contract, not a method or benchmark result.

## Validate and merge the two PAIR scorer runs

Do not concatenate the two scorer CSVs by hand. Use the deterministic merge
gate to bind both method runs to the same pre-frozen manifest:

```text
python merge_paired_metrics.py \
  --expected-manifest <RUN>/04_preflight/paired_frame40_manifest.csv \
  --expected-manifest-sha256 <pre-frozen-manifest-sha256> \
  --metric-csv-a metrics_genstereo.csv \
  --metric-csv-b metrics_zerostereo.csv \
  --failure-csv-a failures_genstereo.csv \
  --failure-csv-b failures_zerostereo.csv \
  --method-a GenStereo \
  --method-b ZeroStereo \
  --expected-variant official_native \
  --required-metrics psnr ssim \
  --output-csv metrics_per_sample.csv \
  --summary-json metrics_per_sample.merge.json
```

The merger requires unique `method/sample_id` keys, exact scorer method and
variant labels, finite metrics, manifest-matching sample metadata, identical
scorer schemas, and exact success-or-failure accounting for every manifest
sample. Missing/failure ID sets must be symmetric across GenStereo and
ZeroStereo; an unrecorded or one-sided failure is an error. By default, even
symmetric failures stop the merge. `--allow-incomplete` permits only a
symmetric partial panel when that policy was explicitly accepted and frozen
before execution; the merge and downstream analyzer must then both use
`--allow-incomplete` from the start, and the decision config must declare the
same policy.

The canonical CSV is ordered by frozen-manifest row and then method A/method B,
with a fixed base-column order and sorted metric columns. The summary records
all source hashes, denominator accounting, failure IDs/reasons, output hash,
and merger-source hash. Neither output is silently overwritten; use
`--overwrite` only for an intentional rebuild.

## G0 geometry preparation gate

RGB alone is insufficient for GenStereo or ZeroStereo if their G0 interface
requires oracle disparity. Decode source depth with the canonical contract:

```text
q = 0: invalid
z_m = 0.1 * 50000 ** ((q - 1) / 65534), for q > 0
```

Only after validating the rectification, sign, pixel-unit, invalid-value, and
occlusion conventions may disparity be derived as `d_px = baseline_m *
fx_px / z_m`. The staged evaluator currently leaves `gt_disparity_npz` empty
and has no depth-to-disparity preparation step, so its SD-GT path is not
available until this gate is implemented and passes an end-to-end smoke test.

## Analyze a same-scene baseline rerun

Use the validated `metrics_per_sample.csv` from the merger above. Its analyzer
contract contains at least:

```text
method,sample_id,pair_id,scene_label,frame_index,baseline_cm,baseline_bin_cm,psnr,ssim,lpips
```

Then analyze one metric at a time:

```text
python analyze_paired_baseline.py \
  --input-csv metrics_per_sample.csv \
  --expected-manifest <RUN>/04_preflight/paired_frame40_manifest.csv \
  --metric psnr \
  --bootstrap-iterations 5000 \
  --seed 20260724 \
  --output-json paired_psnr.json \
  --output-md paired_psnr.md
```

Use `--lower-is-better` for LPIPS or an error metric. By default the analyzer
rejects duplicate/nonfinite rows and unbalanced method panels. Frames are
averaged within pair before pair-to-scene/bin aggregation; confidence
intervals resample scenes. Cross-bin method-ordering tests use only scenes
shared by both bins and report paired difference-in-differences intervals.

The shipped schema example freezes `allow_incomplete=false`, so the merge and
analyzer command blocks above both omit `--allow-incomplete`. If the authors
instead approve `allow_incomplete=true` before execution, add
`--allow-incomplete` to both commands from the start, even if the eventual run
has zero failures. Never change that flag after inspecting failures.

## Validate the complete PAIR decision rule

`analyze_paired_baseline.py` intentionally retains its original report
semantics. Its JSON contains endpoint and difference-in-differences results,
but not the paired per-scene data needed to test a difference between method
slopes.

Before any model outputs are inspected, copy and author-approve
`pair_decision_config.example.json`, choose the metric-specific values, and
record the file's SHA-256. The example values are a schema illustration, not
post-hoc permission to use them. The frozen config binds the metric direction,
method orientation, endpoint bins, all sample/scene coverage thresholds,
minimum scenes, slope alternative, bootstrap count and seed, analyzer
incomplete-panel policy, confidence level, slope-bootstrap seed offset, and
the exact ledger/missingness requirements.

Run the independent validator with that pre-frozen config, the analyzer JSON,
the exact metric CSV named by that report, the expected manifest, and both
scorer failure ledgers:

```text
python validate_pair_decision.py \
  --analyzer-json paired_psnr.json \
  --input-csv metrics_per_sample.csv \
  --expected-manifest <RUN>/04_preflight/paired_frame40_manifest.csv \
  --decision-config pair_decision_config.psnr.json \
  --expected-decision-config-sha256 <pre-frozen-decision-config-sha256> \
  --metric psnr \
  --method-a GenStereo \
  --method-b ZeroStereo \
  --bin-a "[1,10)" \
  --bin-b "[100,150]" \
  --failure-csv-a failures_genstereo.csv \
  --failure-csv-b failures_zerostereo.csv \
  --minimum-coverage 0.95 \
  --minimum-endpoint-scene-coverage 0.95 \
  --minimum-slope-scene-coverage 0.95 \
  --minimum-common-scenes 2 \
  --slope-alternative two-sided \
  --output-json paired_psnr.decision.json
```

The validator requires the current analyzer JSON schema fields
`input_csv_sha256`, `expected_manifest_sha256`, `metric`,
`higher_is_better`, `allow_incomplete`, `method_input_row_counts`,
`balanced_sample_count`, `methods`, `bootstrap_iterations`, `seed`, and the
requested entry in `balanced_cross_bin_comparisons`. It independently rebuilds
frame-to-pair and scene/bin aggregation from the raw CSV, checks the analyzer
endpoint and DiD estimates/CIs, and bootstraps the direct
`method_a - method_b` scene-slope difference. Every critical analyzer/CLI
parameter must exactly match the frozen config, and the observed config hash
must match the predeclared hash.

Both failure CSVs may be omitted for diagnostic use, but then the completeness
gate and every positive decision are forced false. A positive ordering-change
flag requires opposite endpoint signs, endpoint CIs on opposite sides of zero,
a DiD CI excluding zero in the effect direction, at least 95% coverage for
both methods, identical missing-ID sets, matching failure ledgers, and no
unexpected IDs.

Sample coverage alone is not sufficient. From the expected manifest, the
validator derives (1) scenes expected to contain both requested endpoint bins
and (2) scenes expected to contain at least two distinct baselines. It reports
expected/actual scene counts and coverage for both sets. Ordering-change and
direct-slope positive flags both require both scene-coverage gates to meet the
configurable thresholds above, which default to 95%. If either scene gate
fails, the overall claim is `PARTIAL` and both supported flags remain false.
`--minimum-common-scenes` remains an independent absolute lower bound.

Structural, schema, hash, aggregation, or analyzer/raw mismatches raise an
error and do not write a decision file. The emitted schema-v2 sorted-key JSON
has no timestamp and records all source hashes, sample and scene denominators,
endpoint/DiD statistics, the direct slope effect/CI, decision flags, and claim
boundary; the CLI prints its SHA-256 after writing. The Python API is strict by
default. Its explicit `allow_unfrozen_decision_config=True` mode is diagnostic
only: it emits `PARTIAL` / `NOT_CLAIMABLE` and forces every positive decision
flag false. That escape hatch is intentionally absent from the scientific CLI.

## Render the paired-response utility figure

`render_pair_utility_figure.py` is the deterministic presentation layer for
`ACT-UTILITY-FIG-01`. It requires the canonical merged per-sample metric CSV
and the corresponding validated `paired_*.decision.json`; the CSV hash,
validator-source hash, metric, direction, denominators, and exact two-method
panel are checked before any artifact is written.

```text
python render_pair_utility_figure.py \
  --input-csv metrics_per_sample.csv \
  --decision-json paired_psnr.decision.json \
  --output-plot-data-csv paired_psnr.figure.csv \
  --output-png paired_psnr.figure.png \
  --output-caption-txt paired_psnr.caption.txt \
  --output-caption-json paired_psnr.caption.json
```

Only `GenStereo` and `ZeroStereo` are accepted, explicitly as a within-G0
comparison. Frames are averaged within pair and then within scene/bin. Each
point is a scene-balanced mean positioned at that bin's mean realized
`baseline_cm`; error bars are deterministic 95% scene-cluster bootstrap
intervals. The PNG displays per-bin scene N and the global sample plus
endpoint/slope scene coverage. The plot-data CSV additionally exports per-bin
scene, pair, and sample N.

Caption language never comes from visual inspection. It has exactly four
validator-driven branches: `ORDERING_SUPPORTED`, `SLOPE_ONLY`,
`VALID_NEGATIVE`, and `PARTIAL`. A line crossing cannot create a reversal
claim. The caption JSON records the complete caption, coverage, curve
definition, decision flags, input/analyzer/manifest/config/validator/plotter
hashes, and output CSV/PNG/caption hashes. Matplotlib is imported lazily; if it
is unavailable, the command fails with an explicit dependency error. PDF is
optional via `--output-pdf`.

## Validate the G1 adherence/sensitivity experiment

The G1 validator is independent of the eventual StereoSpace inference wrapper.
It consumes:

- an expected manifest with `sample_id,scene_label`;
- a tidy metric CSV with `condition,sample_id,<metric>`;
- a unified failure ledger with
  `condition,sample_id,stage,error_type,error`; and
- a frozen perturbation JSON.

The only accepted conditions, in frozen order, are:

```text
correct, half_b, double_b, shuffled_b, wrong_fx, product_matched
```

The perturbation JSON uses
`stereogenbench-g1-perturbation-config-v2`. All keys below are required and
the transform semantics are validated:

```json
{
  "schema_version": "stereogenbench-g1-perturbation-config-v2",
  "conditions": [
    "correct",
    "half_b",
    "double_b",
    "shuffled_b",
    "wrong_fx",
    "product_matched"
  ],
  "main_controls": ["half_b", "double_b", "shuffled_b", "wrong_fx"],
  "product_condition": "product_matched",
  "direction_agreement_threshold": 0.8,
  "multiplicity": "bonferroni",
  "equivalence_margin": 0.2,
  "family_alpha": 0.05,
  "metric": "psnr",
  "higher_is_better": true,
  "perturbations": {
    "correct": {
      "baseline": {"operation": "identity"},
      "fx": {"operation": "identity"}
    },
    "half_b": {
      "baseline": {"operation": "scale", "factor": 0.5},
      "fx": {"operation": "identity"}
    },
    "double_b": {
      "baseline": {"operation": "scale", "factor": 2.0},
      "fx": {"operation": "identity"}
    },
    "shuffled_b": {
      "baseline": {
        "operation": "shuffle_across_samples",
        "seed": 20260725,
        "scope": "expected_manifest",
        "derangement": true
      },
      "fx": {"operation": "identity"}
    },
    "wrong_fx": {
      "baseline": {"operation": "identity"},
      "fx": {"operation": "scale", "factor": 0.5}
    },
    "product_matched": {
      "baseline": {"operation": "scale", "factor": 2.0},
      "fx": {"operation": "scale", "factor": 0.5},
      "constraint": "preserve_b_times_fx"
    }
  }
}
```

The numeric `0.8` threshold and `0.2` margin above are schema examples only,
not approved scientific values. Freeze metric-specific values from an
author-accepted minimum meaningful effect before any model outputs are
inspected, and use the same values in the JSON and CLI.

The six conditions, four main controls, product condition, transform
semantics, metric direction, family alpha, multiplicity rule, threshold, and
equivalence margin are cross-checked against the validator constants and CLI
arguments. `half_b` must use exactly \(0.5B\), `double_b` exactly \(2B\), the
shuffle must be a frozen derangement over the expected manifest, `wrong_fx`
must be non-identity, and the two product-matched factors must both be
non-identity and multiply to one. Freeze and supply the perturbation-config
hash before the run.
`--expected-perturbation-config-sha256` is mandatory in the scientific CLI;
computing a hash only after seeing the results is not accepted as
predeclaration:

```text
python validate_g1_adherence.py \
  --expected-manifest g1_expected_manifest.csv \
  --input-csv g1_psnr.csv \
  --failure-csv g1_failures.csv \
  --perturbation-config g1_perturbation_config.json \
  --expected-perturbation-config-sha256 <frozen-sha256> \
  --metric psnr \
  --higher-is-better \
  --direction-agreement-threshold 0.8 \
  --multiplicity bonferroni \
  --equivalence-margin 0.2 \
  --minimum-coverage 0.95 \
  --output-json g1_psnr.decision.json
```

Use `--lower-is-better` for LPIPS or an error metric. Optional expected hashes
for the manifest, metric CSV, and failure ledger can be supplied with
`--expected-manifest-sha256`, `--expected-input-sha256`, and
`--expected-failure-sha256`.

The main adherence gate contains exactly four controls:
`half_b`, `double_b`, `shuffled_b`, and `wrong_fx`.
For each, samples are averaged within scene, the validator reports the paired
`correct - control` effect with both its nominal 95% interval and its
multiplicity-adjusted interval, and scenes are the bootstrap clusters. The
multiplicity rule uses a Bonferroni-adjusted interval with
`alpha = 0.05 / 4`; every adjusted interval must exclude zero in the
predeclared favorable direction and every scene-direction agreement rate must
meet the frozen threshold.

`product_matched` is excluded from that main gate. It has a separate paired
equivalence result: its confidence interval must lie completely inside the
predeclared `[-margin,+margin]` interval. A missing, zero, or negative margin
can never yield positive equivalence. The stronger B-times-fx specificity flag
requires both the four-control main gate and product-matched equivalence.

The decision-v3 statuses keep these questions independent:

- top-level `claim.status` and `main_adherence_status` answer the primary
  adherence question only (`PARTIAL`, `VERIFIED_POSITIVE`, or
  `VALID_NEGATIVE`);
- `product_equivalence_status` reports the separate equivalence test; and
- `bfx_specificity_status` reports the stronger conjunction of the two gates.

A passed main gate therefore remains `VERIFIED_POSITIVE` even if
product-matched equivalence fails. Conversely, product equivalence alone does
not turn a failed main-adherence result positive. If no equivalence margin was
predeclared, the product status is `NOT_TESTED` and the specificity status is
`NOT_CLAIMABLE`, rather than a negative finding.

Every condition reports expected, successful, failed, missing, sample
coverage, and scene coverage counts. Positive results require at least 95%
sample and scene coverage for every condition, identical missing-sample sets,
an exact unified failure ledger, and enough common scenes. Omitting the ledger
is permitted only for diagnosis and yields `PARTIAL`; coverage or ledger
failures also force every positive flag false. Unknown conditions, malformed
schemas, duplicate rows, nonfinite metrics, provenance hash mismatches, and
perturbation-config/CLI disagreements raise an error before output is written.
The validator does not infer camera-interface bounds from
`sample_id,scene_label`. Before inference, the wrapper must separately freeze
the intersection that is legal for all six transforms and prove from its
metadata/log that it did not silently clip or replace any requested \(B,f_x\).
The validator's common-success accounting is not a substitute for that
inference-side no-clipping gate.
The Python API is also strict by default. Its explicit
`allow_unfrozen_perturbation_config=True` diagnostic mode records the observed
hash but forces the result to `PARTIAL` and every positive gate false; that
escape hatch is intentionally not exposed by the scientific CLI.

The sorted-key JSON records every input SHA-256 plus the validator name,
version, output schema version, and validator-source SHA-256. It contains no
timestamp, so identical inputs and parameters serialize identically. The CLI
prints the final output SHA-256 after writing.

## Analyze resolution robustness

Create a per-scene or per-frame CSV with:

```text
method,variant,sample_id,scene_label,psnr,ssim,lpips
```

`variant` must identify a documented inference/scoring path, such as
`official_native`, `common_input`, or `scorer_416x240`.

```text
python analyze_resolution_ranking.py \
  --input-csv resolution_metrics.csv \
  --expected-manifest ../../results/server_ready/paired_baseline_all_frame40_manifest.csv \
  --metric psnr \
  --reference-variant official_native \
  --output-json resolution_psnr.json \
  --output-md resolution_psnr.md
```

The report includes paired per-method deltas, method rankings, Spearman
correlation with the reference ranking, and paired method-ordering contrasts.
With only two methods, Spearman can only be +1 or -1 and is a descriptive
check, not the primary robustness evidence.

### Stage A: fixed-prediction scorer-grid sensitivity

`EXP-RES-SCORER-01` uses the same analyzer and validator, but its config must
set:

```text
experiment_id=EXP-RES-SCORER-01
study_scope=evaluator_grid_only
reference_variant=scorer_832x480
```

The config must contain exactly `scorer_416x240`, `scorer_624x360`, and
`scorer_832x480`. All three are `shared_ranking` variants applicable to every
ranking method. Each must provide explicit `input`, `preprocess`,
`native_output`, and `scoring_grid` mappings. The first three mappings must be
identical across variants; only `scoring_grid` may differ, and its dimensions
must match the variant name exactly.

The complete Stage A raw metric CSV must also contain:

```text
prediction_root,prediction_relpath,prediction_sha256,
prediction_native_width,prediction_native_height,
target_rgb_relpath,target_rgb_sha256,target_native_width,target_native_height,
score_width,score_height
```

For every method/sample, all successful grid rows must name the same prediction
root, relative path, SHA-256, and native shape. For every sample, all methods
and grids must name the same target relative path, SHA-256, and native shape.
`score_width,score_height` must be exactly 416x240, 624x360, or 832x480 for the
corresponding variant. Missing, malformed, or changed provenance fails closed;
the validator never treats a matching filename as proof of matching bytes.

Run the analyzer with `--reference-variant scorer_832x480`. The resulting
decision may describe scorer-grid sensitivity, a scoped supported reversal,
or equivalence-backed stability under the frozen margins. It cannot establish
input-resolution, preprocessing, latent-resolution, or native-output
robustness; those remain Stage B questions.

## Validate the frozen resolution decision

`validate_resolution_decision.py` is the fail-closed decision layer for
both `EXP-RES-SCORER-01` Stage A and `EXP-RES-METHOD-01` Stage B; it does not
change the analyzer above. Before inspecting model outputs, freeze a JSON
config and preserve its SHA-256. The scientific CLI requires that expected
hash and rejects a config changed after the fact.

The config schema is `stereogenbench-resolution-plan-v1`. It declares:

- every metric, direction, and metric unit;
- `study_scope=evaluator_grid_only` with `experiment_id=EXP-RES-SCORER-01`, or
  `study_scope=method_level_resolution` with
  `experiment_id=EXP-RES-METHOD-01`;
- the reference variant and all ranking methods;
- an exact `expected_cells` method-by-variant matrix;
- each variant as either `shared_ranking` or
  `method_only_sensitivity`;
- either a frozen `config_id`, or separate nonempty `input`, `preprocess`,
  `native_output`, and `scoring_grid` mappings for each variant;
- sample/scene coverage thresholds, bootstrap settings, and seed;
- every primary method-pair-by-candidate-variant-by-metric contrast;
- a named Bonferroni family and alpha for each primary contrast; and
- a positive metric-unit equivalence margin, or explicit `null`, per contrast.

A minimal two-method shape is:

```json
{
  "schema_version": "stereogenbench-resolution-plan-v1",
  "experiment_id": "EXP-RES-METHOD-01",
  "study_scope": "method_level_resolution",
  "ranking_methods": ["GenStereo", "ZeroStereo"],
  "reference_variant": "official_native",
  "minimum_coverage": 0.95,
  "minimum_scene_coverage": 0.95,
  "minimum_common_scenes": 2,
  "bootstrap_iterations": 5000,
  "seed": 20260724,
  "metrics": {
    "psnr": {"higher_is_better": true, "unit": "dB"}
  },
  "variants": {
    "official_native": {
      "scope": "shared_ranking",
      "applicable_methods": ["GenStereo", "ZeroStereo"],
      "config_id": "official-native-frozen-v1"
    },
    "common_input": {
      "scope": "shared_ranking",
      "applicable_methods": ["GenStereo", "ZeroStereo"],
      "config_id": "common-input-frozen-v1"
    },
    "genstereo_highres": {
      "scope": "method_only_sensitivity",
      "applicable_methods": ["GenStereo"],
      "config_id": "genstereo-highres-frozen-v1"
    }
  },
  "expected_cells": [
    {"method": "GenStereo", "variant": "official_native"},
    {"method": "ZeroStereo", "variant": "official_native"},
    {"method": "GenStereo", "variant": "common_input"},
    {"method": "ZeroStereo", "variant": "common_input"},
    {"method": "GenStereo", "variant": "genstereo_highres"}
  ],
  "families": {
    "psnr_primary": {"alpha": 0.05, "multiplicity": "bonferroni"}
  },
  "primary_contrasts": [
    {
      "id": "psnr_genstereo_vs_zerostereo_common_input",
      "metric": "psnr",
      "method_a": "GenStereo",
      "method_b": "ZeroStereo",
      "reference_variant": "official_native",
      "candidate_variant": "common_input",
      "family": "psnr_primary",
      "equivalence_margin": null,
      "equivalence_unit": null
    }
  ]
}
```

The identifiers and numeric thresholds above are schema examples, not approved
scientific choices. A margin must be chosen in the metric's declared unit from
an author-accepted minimum meaningful change before results are inspected.

The existing analyzer requires a Cartesian panel. Therefore run it once per
metric on a deterministic CSV projection containing only the shared ranking
cells. Pass the validator the complete raw CSV, including any legal
method-only cells. The validator resolves each analyzer report's recorded
source CSV, verifies its physical SHA-256 and expected-manifest hash, and
requires that projection to match the corresponding rows and values in the
complete raw CSV exactly.

Create that projection from the frozen config rather than filtering rows by
hand:

```text
python prepare_resolution_projection.py \
  --input-csv resolution_metrics_full.csv \
  --expected-input-sha256 <raw-csv-sha256> \
  --expected-manifest resolution_expected.csv \
  --expected-manifest-sha256 <manifest-sha256> \
  --config-json resolution_plan.json \
  --expected-config-sha256 <pre-frozen-config-sha256> \
  --metric psnr \
  --output-csv resolution_psnr.shared.csv \
  --summary-json resolution_psnr.shared.summary.json

python analyze_resolution_ranking.py \
  --input-csv resolution_psnr.shared.csv \
  --expected-manifest resolution_expected.csv \
  --metric psnr \
  --reference-variant official_native \
  --bootstrap-iterations 5000 \
  --seed 20260724 \
  --output-json resolution_psnr.json \
  --output-md resolution_psnr.md
```

The projection tool rejects undeclared cells, duplicate
method/variant/sample keys, unknown samples, manifest scene mismatches, and
nonfinite selected-metric values. It orders rows by expected-manifest row,
shared variant, and frozen method order; excludes method-only cells; records
the config-contract dependency hash; and writes the projection SHA-256 plus a
per-cell accounting summary. Existing outputs require explicit `--overwrite`.
If the summary says `requires_analyzer_allow_incomplete=true`, the analyzer
also needs its explicit `--allow-incomplete` flag; that is only an analyzer
execution fact. The independent validator still decides whether coverage,
symmetry, and the full failure ledger permit any scientific claim.

Then repeat `--analyzer-json` once per configured metric:

```text
python validate_resolution_decision.py \
  --analyzer-json resolution_psnr.json \
  --input-csv resolution_metrics_full.csv \
  --expected-manifest resolution_expected.csv \
  --failure-ledger resolution_failures.csv \
  --config-json resolution_plan.json \
  --expected-config-sha256 <pre-frozen-config-sha256> \
  --expected-input-sha256 <raw-csv-sha256> \
  --expected-manifest-sha256 <manifest-sha256> \
  --expected-failure-sha256 <failure-ledger-sha256> \
  --output-json resolution_psnr.decision.json
```

The unified failure ledger schema is:

```text
method,variant,sample_id,stage,error_type,error
```

Every absent expected cell/sample must have exactly one ledger row, and no
successful row may also appear as a failure. The validator reports
`N_expected/N_success/N_failure`, sample and scene coverage, missing IDs, and
failure-reason counts for every legal cell. Positive flags require at least
the frozen coverage thresholds, an exact full ledger, identical missing-ID
sets across every shared ranking cell, and identical missing IDs between each
method-only variant and that method's reference cell. Omitting the ledger is
diagnostic-only: the result becomes `PARTIAL` and every positive flag is
closed.

For each frozen primary contrast, scenes are bootstrap units. A Bonferroni
family contains three interval decisions per contrast: the reference
method-gap endpoint, candidate endpoint, and candidate-minus-reference DiD.
A supported reversal requires opposite endpoint point estimates, both
multiplicity-adjusted endpoint intervals excluding zero on opposite sides,
the adjusted DiD interval excluding zero in its effect direction, and every
completeness/family gate.

The report preserves both `nominal_ci95` and `multiplicity_adjusted_ci`.
Do not call the latter an adjusted 95% interval: its alpha is
`family_alpha / (3 * number_of_contrasts_in_the_family)`. Report that adjusted
alpha/confidence level whenever the adjusted interval drives a decision.

Ranking stability is stricter. It requires an exhaustive primary scope across
all configured metrics, shared candidate variants, and method pairs; every
contrast must have a predeclared metric-unit margin; and every adjusted DiD
interval must lie wholly within its margin with all family rules passing.
Without a margin the strongest valid negative output is
`NO_SUPPORTED_REVERSAL`, never stability. A method-only variant is emitted
only under `method_only_sensitivity` with `ranking_eligible=false`; it cannot
create a ranking, reversal, or stability claim.

Malformed schemas, duplicate/unexpected rows, nonfinite metrics, config/hash
mismatches, analyzer-source mismatches, and changed aggregation raise an error
without a decision file. Coverage, symmetric-missingness, or ledger failures
produce a deterministic `PARTIAL` record. The sorted-key output records the
output schema, validator version, validator-source SHA-256, every input/report
hash, all denominators and intervals, family decisions, and the claim
boundary. It contains no timestamp; the CLI prints the final output SHA-256.

## Validate the renderer-grounded depth canary

`validate_depth_canary.py` is the CPU-only, fail-closed decision layer for
`EXP-DEPTH-CANARY-01`. It does not launch Unreal Engine, infer scene geometry
from a released dataset, or make an existing negative geometry audit pass.
Unreal must first render the analytic fixtures through the exact generation
path. The validator then checks the frozen expectations and the persisted
raw/encoded/decoded observations.

Prepare the files in this order:

1. Write the strict fixture-manifest CSV and record its SHA-256.
2. Put that digest, the renderer/build/scene/material identities, all required
   fixture IDs, and all tolerances in the config JSON.
3. Freeze the config and its SHA-256 before inspecting renderer observations.
4. After the render/extraction step, record independent expected SHA-256 values
   for the observations CSV and the raw, encoded, and decoded artifacts.
5. Run this validator with every expected hash. A mismatch is an error, not a
   partial scientific result.

The config schema is `stereogenbench-depth-canary-config-v1`:

```json
{
  "schema_version": "stereogenbench-depth-canary-config-v1",
  "experiment_id": "EXP-DEPTH-CANARY-01",
  "renderer_provenance": {
    "unreal_version": "<exact version>",
    "generation_build_sha256": "<64 hex>",
    "scene_sha256": "<64 hex>",
    "material_sha256": "<64 hex>",
    "render_command_sha256": "<64 hex>"
  },
  "fixture_manifest_sha256": "<64 hex>",
  "required_normal_fixture_ids": ["fronto_01", "slanted_01"],
  "discriminative_fixture_ids": ["fronto_01", "slanted_01"],
  "required_boundary_fixture_ids": [
    "boundary_invalid",
    "boundary_lower",
    "boundary_upper"
  ],
  "minimum_fixture_coverage": "<predeclared number in (0,1]>",
  "tolerances": {
    "code_units": "<predeclared nonnegative integer>",
    "metres": "<predeclared positive number>",
    "projection_residual_px": "<predeclared positive number>"
  },
  "codec": {
    "encoding": "log",
    "invalid_code": 0,
    "min_depth_m": 0.1,
    "max_depth_m": 5000.0,
    "valid_levels": 65534,
    "rounding": "nearest_even"
  }
}
```

The placeholders above are schema documentation, not approved scientific
thresholds. Choose the tolerances before rendering. The codec object must match
the released canonical log-depth contract exactly.

The fixture manifest has one row per analytic pixel/sample and exactly these
columns:

```text
fixture_id,sample_id,fixture_type,expected_valid,expected_boundary,plane_distance_m,plane_slant_deg,fov_deg,baseline_m,fx_px,fy_px,cx_px,cy_px,camera_pose_id,pixel_x,pixel_y,expected_optical_axis_m,expected_ray_range_m,expected_optical_axis_code,expected_ray_range_code,expected_optical_axis_projection_x_px,expected_optical_axis_projection_y_px,expected_ray_range_projection_x_px,expected_ray_range_projection_y_px
```

Normal `fixture_type` values are `fronto_parallel`, `slanted`, and `off_axis`.
They require finite geometry/intrinsics plus precomputed optical-axis and
ray-range depth, code, and 2D projection expectations. Expected codes are
independently checked against the canonical encoder. The frozen design must
contain discriminative fronto-parallel and slanted/off-axis fixtures, at least
two FOV settings, and at least two baseline settings. Every predeclared
discriminative fixture must contain an expectation separation larger than at
least one corresponding frozen tolerance.

Boundary rows use `fixture_type=boundary`, empty projection fields, and one of
`invalid`, `lower`, or `upper`. The required boundary fixtures must jointly
cover all three labels. Codes `1` and `65535` test stored boundary semantics;
they do not prove whether the source value was exactly on the boundary or was
clipped.

The observations CSV has exactly:

```text
fixture_id,sample_id,raw_depth_m,encoded_code,decoded_depth_m,observed_valid,observed_boundary,observed_projection_x_px,observed_projection_y_px
```

Use an empty raw/decoded value for the invalid-code case, never a textual NaN
or infinity. The validator checks raw-to-code encoding, code-to-metre decoding,
valid/boundary flags, convention-specific code and metre errors, and Euclidean
projection residuals. It also hashes the complete source artifacts supplied on
the CLI; the observations extractor remains part of the external frozen
generation evidence and is not replaced by this CPU validator.

Example invocation:

```text
python validate_depth_canary.py \
  --config depth_canary_config.json \
  --expected-config-sha256 <pre-render-config-sha256> \
  --fixture-manifest depth_canary_fixtures.csv \
  --observations depth_canary_observations.csv \
  --expected-observations-sha256 <observations-sha256> \
  --raw-artifact depth_canary_raw.npz \
  --expected-raw-artifact-sha256 <raw-sha256> \
  --encoded-artifact depth_canary_depth.mkv \
  --expected-encoded-artifact-sha256 <encoded-sha256> \
  --decoded-artifact depth_canary_decoded.npz \
  --expected-decoded-artifact-sha256 <decoded-sha256> \
  --output-json depth_canary.decision.json
```

Every fixture reports total, observed, valid, invalid, missing, observation
coverage, valid coverage, common-contract mismatches, convention-specific
mismatches, and max/p50/p95 code, raw-metre, decoded-metre, and projection
errors. Boundary fixtures have a separate pass and mismatch table.

The decision rule is exact:

- `OPTICAL_AXIS_SUPPORTED` requires optical-axis to pass every required normal
  fixture and ray range to fail at least one predeclared discriminative fixture.
- `RAY_RANGE_SUPPORTED` is the symmetric rule.
- If both conventions pass, both fail, or the competing failure occurs only
  outside the discriminative set, the complete result is `INCONCLUSIVE`.
- Missing rows, invalid normal observations, coverage below the frozen minimum,
  a codec/data-contract mismatch, or any boundary failure makes the result
  `PARTIAL` and closes both positive flags.
- Schema, config, source-hash, duplicate-ID, unexpected-ID, or manifest/config
  mismatches raise an error and do not write a decision file.

The output is sorted-key deterministic JSON with no timestamp. It records the
output schema, validator version and source SHA-256, frozen renderer
provenance, every input/artifact hash, per-fixture accounting, exact decision
flags, and the claim boundary. The CLI prints the final output SHA-256. Even a
unique convention result applies only to the exact hashed renderer path; it
does not restore the retracted Table 3 row or turn the existing v3.1 negative
gate into a certificate.

## Important evaluator note

The current staged video evaluator supports frame stride and maximum frame
count, but not explicit frame indices. `--frame-stride 20` evaluates frames
0/20/40/60/80; it must not be described as frames 20/40. The implemented
frame-level PNG scorer above is the default contract for the paired PSNR,
SSIM, and optional LPIPS rebuttal runs.

Only if sequence/distributional metrics are required should the server instead
materialize strictly aligned clips plus a 27-column evaluator manifest or add
and test an explicit `--frame-indices` option in the video evaluator.

## Claim boundary

- A manifest is not a model result.
- A scorer-resolution comparison is not automatically an input-resolution
  ablation.
- Ranking stability must be checked for every predeclared metric and legitimate
  variant; it must not be inferred from the GT-only interpolation control.
- A same-scene result must report the scene cluster as the resampling unit.
- New current-release results must not be called a reproduction of submitted
  Appendix J.
- A ranking change should be claimed only when the paired scene-level interval
  supports the sign change; otherwise report the point estimate and
  uncertainty without reversal language.

## Tests

```text
python -m unittest discover -s tests -v
```

The focused suite covers manifest expansion, strict panel analysis,
frame-scorer metric semantics, PAIR decision validation, independent G1
adherence/equivalence/specificity statuses, resolution reversal/equivalence
decisions for two and three-plus methods, non-Cartesian method-only
sensitivity variants, config-driven deterministic shared-ranking projection,
high/lower metric directions, fail-closed sample/scene completeness and
failure-ledger checks, mandatory pre-frozen config/hash/schema checks,
duplicate detection, deterministic serialization, and prediction
path-containment checks.
