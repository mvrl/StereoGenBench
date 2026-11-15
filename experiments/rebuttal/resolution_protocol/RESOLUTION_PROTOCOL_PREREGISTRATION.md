# StereoGenBench resolution protocol preregistration

Status: frozen before the 2026-07-28 RIS submission.

Execution note: this document freezes the complete evidence program. The
initial RIS chain covered by the companion execution contract is tranche T1:
image PSNR/SSIM scorer-policy controls plus fresh GenStereo/ZeroStereo
official-vs-512 inference. Fresh-output-by-scorer interaction, the exact video
panel, LPIPS/geometry, FID, and FVD require their own hash-frozen executable
contracts before they can produce claimable results. Planned rows in this
document are not results and must not be described as already submitted.

## 1. Scientific question and claim boundary

This study separates four estimands that must not be collapsed into a single
notion of "fairness":

1. **E1 — release-faithful system performance.** Each public pipeline is run
   at its documented or author-supported operating point.
2. **E2 — shared-input sensitivity.** The same model is rerun at a common
   input shape where the unmodified public pipeline can execute.
3. **E3 — scoring-path sensitivity.** The exact same frozen prediction bytes
   are rescored under alternative prediction/target mappings.
4. **E4 — inference-by-scorer interaction.** E2 is repeated across scoring
   grids/adapters to test whether the operating-point effect depends on the
   evaluation path.

Table 5 is interpreted as E1, a pipeline-level comparison. It is not described
as an architecture-only, compute-matched, or resolution-controlled ranking.
A common input size is a sensitivity control, not an intrinsically fair ground
truth, because it perturbs different trained pipelines unequally.

The current evidence is insufficient to claim that resolution cannot change an
overall conclusion. A reduced 22-scene diagnostic changed the GenStereo minus
ZeroStereo PSNR gap from +2.037 dB at release-native operating points to
+0.073 dB at common 512 square input; the paired difference-in-differences was
-1.963 dB with a 95% scene-bootstrap interval of [-2.568, -1.446]. No PSNR
point-order reversal was observed in that reduced panel, but absence of an
observed reversal is not evidence of ranking equivalence.

## 2. Primary evaluator rule

For frame-wise metrics, the sole primary cross-method protocol is:

```
prediction at model-native output -> direct transform -> 832 x 480
original exact GT at 1280 x 1280 -> direct transform -> 832 x 480
```

Prediction and GT are transformed independently with the same frozen adapter
and interpolation rule. GT never passes through a method-specific working size
in the primary ranking. Such a route would give different methods different
quality references and would add a method-dependent interpolation chain.

The phrase "image and video use the same pipeline" is restricted to frame-wise
PSNR, SSIM, LPIPS, EMatch, P-PSNR, and SD. FID additionally uses the frozen
Inception 299-square feature transform. FVD is a separate sequence-level
16-frame I3D protocol with an internal 224-square transform and must not be
described as an 832 x 480 frame-wise score.

## 3. Inference operating-point matrix

### Confirmatory cells

| ID | Media | Methods | Operating point | Panel | Seeds |
|---|---|---|---|---|---|
| I0 | image | GenStereo, ZeroStereo | release-native | 281 scenes / 833 tasks | 42, 314159, 271828 |
| I1 | image | GenStereo, ZeroStereo | common 512 x 512 fresh inference | same | same |
| I3 | video | SVG, StereoCrafter | release-native and supported common 512 x 512 | stratified sequence panel | same |

I0/I1 are the first full GPU chain. I3 starts only after exact video runner,
checkpoint, sequence manifest, and temporal-output contracts pass the
pre-output asset gate.

### Dose-response and supported-cell extension

| ID | Methods | Candidate input shapes | Interpretation |
|---|---|---|---|
| I2 | GenStereo, ZeroStereo | 512², 768², 1024², 1280² | image G0 dose-response |
| I4 | SVG, StereoCrafter | 512², 576 x 320, 832 x 480 | video shape/aspect diagnostic |
| I5 | remaining Table 5 methods | release-native plus technically supported shared cells | tier-stratified diagnostic |

Every non-native cell is fresh inference. Resizing a native prediction to a
different size never substitutes for fresh inference. Unsupported or failed
cells remain in the ledger with one of:

- `unsupported_shape`
- `oom_under_frozen_budget`
- `timeout_under_frozen_budget`
- `wrapper_or_checkpoint_failure`

They are never silently removed or replaced.

## 4. Scoring-path matrix

The exact same prediction and target byte hashes are reused for all scoring-only
protocols.

| ID | Prediction path | GT path | Ranking use |
|---|---|---|---|
| S0 | direct to 832 x 480 | original GT direct to 832 x 480 | primary cross-method ranking |
| S1a | direct to 416 x 240 | direct to 416 x 240 | scorer-grid diagnostic |
| S1b | direct to 624 x 360 | direct to 624 x 360 | scorer-grid diagnostic |
| S2 | identity at prediction-native grid | direct to that prediction-native grid | within-method diagnostic only |
| S3 | direct to GT-native 1280² | GT identity | common-grid upscale diagnostic |
| S4 | direct to 832 x 480 | GT via method working size, then 832 x 480 | negative-control interpolation-chain diagnostic |

S2 cannot be presented as a fair cross-method leaderboard because the scoring
grid differs by method. S3 does not recover information from a low-resolution
prediction. S4 intentionally quantifies the bias introduced by routing GT
through the model working size; it is excluded from the primary ranking.

## 5. Geometry adapter and interpolation matrix

For S0/S1/S3/S4, prediction and target use the same geometry adapter:

1. historical direct stretch;
2. center crop to target aspect, then resize;
3. aspect-preserving fit with letterbox.

Letterbox PSNR/SSIM is primary only inside the valid-content mask. Unmasked
letterbox scores are emitted solely as a negative control because identical
padding can inflate full-reference metrics.

Interpolation:

- downsampling: bicubic (historical primary), area, bilinear, Lanczos;
- upsampling: bicubic (primary), bilinear, Lanczos;
- area cells are still executed for exhaustive code coverage, but any cell
  whose realized prediction or GT transform contains an upsampling step is
  labeled a code negative control and excluded from scientific contrasts;
- nearest-neighbor RGB is a code negative control only and is excluded from
  scientific conclusions.

Disparity is not processed with RGB kernels. Horizontal disparity is scaled by
`target_width / source_width`, and invalid masks/sentinels are preserved.
Pixel-valued geometry thresholds are recalibrated in proportion to grid width
before EMatch/P-PSNR/SD sensitivity results are interpreted.

## 6. Metric coverage

| Family | S0 | S1 | S2 | S3 | adapter/kernel |
|---|---:|---:|---:|---:|---:|
| PSNR / SSIM | all cells | all | all | all | full |
| LPIPS | all cells | all anchors | all | all | full |
| EMatch / P-PSNR / SD | all cells | scaled-parameter anchors | all | all | bicubic adapters |
| FID | all release/shared cells | anchor grids | all | all | bicubic adapters |
| FVD | full video sequences | anchor grids | all | all | bicubic adapters |

FID real-feature caches are keyed by the complete outer adapter/grid plus the
frozen Inception contract. FVD uses complete sequences and separately reports
historical direct-native-to-I3D-224, S0-pretransform-to-I3D-224,
prediction-native-pretransform-to-I3D-224, and GT-native-pretransform-to-I3D-224.
Frames 20/40 cannot stand in for FVD.

## 7. Sampling and statistics

- Image confirmatory panel: the frozen 281-scene / 833-task manifest.
- Seeds: 42, 314159, 271828, reset immediately before every sample by the
  frozen sample-ID-derived seed rule.
- Video confirmatory panel: at least 22 stratified scenes, four fixed camera
  pairs per scene, complete 81-frame sequences, three seeds.
- Frame-wise aggregation: frame/pair values are averaged within
  seed-by-scene; scenes are equally weighted.
- Inference contrasts: paired two-way seed-by-scene bootstrap, 5,000 draws.
- Scoring-only contrasts: paired scene-cluster bootstrap, 5,000 draws.
- FID/FVD: features and parent sequence IDs are retained; cluster bootstrap
  resamples whole scenes/sequences, never individual frames as independent
  observations.
- Primary family: PSNR and SSIM, Holm/Bonferroni-adjusted as frozen in the
  executable decision contract.
- In the initial two-metric Stage B family, each metric contributes three
  inferential quantities (release-native gap, common-512 gap, and their
  difference-in-differences), so the frozen Bonferroni denominator is six and
  each two-sided interval uses per-tail alpha `0.05 / 6 / 2`.
- Frozen practical-equivalence margins: PSNR/P-PSNR ±0.5 dB, SSIM ±0.005.
  Secondary engineering margins are LPIPS ±0.01, EMatch ±1 percentage point,
  SD within ±10% on a log scale, FID ±5, and FVD ±25. FID/FVD margins are
  engineering stability thresholds, not perceptual equivalence claims.

For each same-tier method pair and metric, report:

1. point reversal;
2. uncertainty-supported reversal (simultaneous intervals exclude zero with
   opposite signs);
3. gap instability (difference-in-differences interval not inside the
   equivalence margin);
4. supported ranking stability (both gaps have the same supported sign and the
   difference-in-differences interval lies wholly inside the margin).

"No observed reversal" is never rewritten as "ranking equivalence."

## 8. Execution and operability gates

Before reading any evaluation metric for a method/shape cell:

1. bind exact repository commit, runner, wrapper, checkpoint, environment,
   manifest, and seed-map hashes;
2. for the initial image tranche, run one fixed sample for every
   method-by-variant-by-seed cell (12 smoke tasks total); the complete
   833-row gate supplies coverage. A later video tranche additionally requires
   one complete 81-frame canary per eligible video cell;
3. require batch size one, no architecture patch, correct output cardinality
   and shape, no OOM, and completion under the frozen timeout;
4. record actual input/output shapes, runtime, and peak allocated/reserved GPU
   memory;
5. retain a complete success/failure ledger.

The RIS GPU chain uses one GPU per task. Each GPU array is throttled to two,
while total concurrent GPUs across this experiment are capped at four. The
primary path uses `general-gpu` without automatic in-place requeue, because the
existing output protocol is intentionally no-overwrite and a preempted attempt
must be restarted under a new attempt identity.

## 9. Independent validation

Publication requires all of:

1. pre-registration hash audit;
2. official-runner and geometry-transform audit;
3. synthetic identity, crop, letterbox-mask, disparity-scale, and clip-count
   tests;
4. independent scorer replay on a frozen 5% sample with tolerances declared
   before replay;
5. complete expected = success + failure accounting for every cell;
6. independent raw-metric statistical replay;
7. blind visual QA of at least 20 random scene/method/protocol triads for
   alignment, crop, padding, channel order, and duplicate frames;
8. a claim inventory binding every rebuttal statement to exact panel,
   protocol, metric, coverage, and decision status.

## 10. Present evidence and allowed wording

The GT-only interpolation control (`native GT -> 512² -> 832 x 480` versus
`native GT -> 832 x 480`) is 37.581 dB / 0.96934 SSIM on average, with a
nontrivial tail (22/281 scenes below 30 dB and 43/281 below 0.95 SSIM). It
quantifies only the interpolation chain and cannot be subtracted from model
scores or used as a substitute for fresh inference.

Allowed current wording:

> Table 5 is a release-faithful system-level comparison. Each public pipeline
> is run at its documented operating point, while predictions and original
> targets are independently mapped to a fixed 832 x 480 frame-wise scoring
> grid. A single shared input size is not intrinsically fair because it
> perturbs different architectures unequally. Our reduced fresh-inference
> diagnostic shows that this perturbation is method-specific and can
> materially change inter-method gaps. We therefore report release-native and
> shared-input results as distinct estimands and test scorer-grid,
> prediction-native-grid, GT-native-grid, aspect-adapter, and interpolation
> sensitivity separately.

The sentence "the effect is too small to overturn the overall conclusion" is
not permitted unless every item in the frozen claim inventory passes its
coverage, reversal, and equivalence gate.
