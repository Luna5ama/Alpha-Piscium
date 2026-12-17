# Global Illumination

Opaque-surface ReSTIR combines screen-space and voxel intersections, with an environment probe and a spatiotemporal denoiser. The [hybrid GI acceptance record](hybrid-gi-acceptance.md) covers ordinary scenes and native Voxy terrain. Pass order comes from [`scripts/programs.main.kts`](../../scripts/programs.main.kts); shared algorithms
live under [`shaders/techniques/gi/`](../../shaders/techniques/gi/) and entry points are in [
`shaders/pass/composite/`](../../shaders/pass/composite/).

The [four-hour GI experiment](../experiments/2026-11-22-gi-continuous.md) records the voxel-tree, material lookup,
denoising and temporal-reuse changes measured against `5ba8718d4`, including paired GPU timings and image comparisons.

In `92599a42d`, the radiance-cache reader checks the traced voxel material after validating the cache entry and reservoir. Early misses skip the material fetch, and hits reuse the owner data already loaded while still rejecting mismatched materials. Across five scenes on an RTX 3080 Ti, the GI, probe, shared Hi-Z and terrain-shadow stages together saved 0.0161–0.0274 ms per frame on average per scene. Whole-frame savings remain undetermined. See the [paired timings, image checks and counterexamples](../experiments/2026-11-27-gi-cache-owner.md).

## Code map

| Path | Responsibility |
| --- | --- |
| [`shaders/techniques/gi/Common.glsl`](../../shaders/techniques/gi/Common.glsl) | Common GI data and accessors |
| [`InitialSample.glsl`](../../shaders/techniques/gi/InitialSample.glsl), [`HybridTrace.glsl`](../../shaders/techniques/gi/HybridTrace.glsl) | Direction sampling and secondary lighting |
| [`Reservoir.glsl`](../../shaders/techniques/gi/Reservoir.glsl), [`PairwiseMISMetadata.glsl`](../../shaders/techniques/gi/PairwiseMISMetadata.glsl) | Reservoir encoding and pairwise-reuse metadata |
| [`ResampleMaterial.glsl`](../../shaders/techniques/gi/ResampleMaterial.glsl) | Material representation used during reuse |
| [`Reproject.glsl`](../../shaders/techniques/gi/Reproject.glsl), [`ReprojectInfo.glsl`](../../shaders/techniques/gi/ReprojectInfo.glsl) | History reprojection |
| [`Irradiance.glsl`](../../shaders/techniques/gi/Irradiance.glsl) | Shared irradiance and shading calculations |
| [`DenoiserEdgeClassification.glsl`](../../shaders/techniques/gi/DenoiserEdgeClassification.glsl), [`DenoiseBlur.glsl`](../../shaders/techniques/gi/DenoiseBlur.glsl) | Denoiser edge and blur kernels |
| [`shaders/techniques/EnvProbe.glsl`](../../shaders/techniques/EnvProbe.glsl) | Environment-probe mapping and sampling |
| [`shaders/techniques/SST2.glsl`](../../shaders/techniques/SST2.glsl), [`HiZ.glsl`](../../shaders/techniques/HiZ.glsl), [`HiZCheck.glsl`](../../shaders/techniques/HiZCheck.glsl) | Screen-space tracing and Hi-Z queries |

## Input preparation

| Order | Stage / pass | Purpose |
| --- | --- | --- |
| 1 | Geometry | Produces depth, normals, roughness, material, and light-map inputs |
| 2 | [`HiZGen`](../../shaders/pass/composite/HiZGen.csh), [`GIDenoiserEdgeClassificationAndVolumetricsDepthLayers`](../../shaders/pass/composite/GIDenoiserEdgeClassificationAndVolumetricsDepthLayers.comp.glsl), [`GIDenoiserEdgeDilation`](../../shaders/pass/composite/GIDenoiserEdgeDilation.comp.glsl), [`GIDenoiserReproject`](../../shaders/pass/composite/GIDenoiserReproject.comp.glsl) | Builds Hi-Z, classifies/dilates GI edges, and reprojects history early |
| 3 | [`DirectLighting`](../../shaders/pass/composite/DirectLighting.glsl) | Consumes the same G-buffer/shadow state before GI, so material decoding is shared |

## Environment probe

The probe preserves low-frequency/history scene information for GI queries that leave the current screen. Its update is
interleaved with GI preparation:

| Order | Pass | Purpose |
| --- | --- | --- |
| 1 | [`EnvProbeUpdate1ReprojectScatter`](../../shaders/pass/composite/EnvProbeUpdate1ReprojectScatter.comp.glsl) | Reprojects and scatters the old probe |
| 2 | [`EnvProbeUpdate2ReprojectDilate`](../../shaders/pass/composite/EnvProbeUpdate2ReprojectDilate.comp.glsl) | Fills reprojection holes twice with `PASS=1` and `PASS=2` |
| 3 | [`EnvProbeUpdate3ReprojectGather`](../../shaders/pass/composite/EnvProbeUpdate3ReprojectGather.comp.glsl) | Gathers valid reprojected data |
| 4 | [`EnvProbeUpdate4ProjectCurrent`](../../shaders/pass/composite/EnvProbeUpdate4ProjectCurrent.comp.glsl) | Projects current-frame results back into the probe |

[`shaders/shadesmith.json`](../../shaders/shadesmith.json) declares both fixed 1024×768 tiles.
`persistent_envProbe` uses RGBA32UI and `persistent_envProbeTemp` uses RGBA16F.
[`ClearEnvProbe`](../../shaders/pass/begin/ClearEnvProbe.comp.glsl) clears the probe when needed.

## ReSTIR pass flow

| Order | Pass | Notes |
| --- | --- | --- |
| 1 | [`GIReSTIRInitalSampleHiZ`](../../shaders/pass/composite/GIReSTIRInitalSampleHiZ.comp.glsl) | Samples a direction and its PDF for the hybrid trace |
| 2 | [`GIReSTIRInitalSampleVoxelFallback`](../../shaders/pass/composite/GIReSTIRInitalSampleVoxelFallback.comp.glsl) | Splats previous primaries, resolves the screen and voxel segments, and shades the nearest hit |
| 3 | [`GIReSTIRTemporalReuse`](../../shaders/pass/composite/GIReSTIRTemporalReuse.comp.glsl) | Reprojects previous reservoirs, samples, hit normals, and material |
| 4 | [`GIReSTIRDuplicationMapDecorrelate`](../../shaders/pass/composite/GIReSTIRDuplicationMapDecorrelate.comp.glsl) | Optional decorrelation |
| 5 | [`GIReSTIRPairedSpatialReuse`](../../shaders/pass/composite/GIReSTIRPairedSpatialReuse.comp.glsl) × 1–4 | Pairwise reuse in batches of seven base samples; accumulates the specular BRDF-ratio resolve |
| 6 | [`GIReSTIRPairedSpatialShade`](../../shaders/pass/composite/GIReSTIRPairedSpatialShade.comp.glsl) | Shades selected samples, blends specular toward the ratio resolve by roughness, and queues neighbor visibility rays |
| 7 | [`GIReSTIRSpatialReuseTrace`](../../shaders/pass/composite/GIReSTIRSpatialReuseTrace.comp.glsl) | Traces the compacted visibility queue; occluded samples contribute zero except the ratio specular |

The four spatial-reuse passes use `PASS_INDEX` 0–3 and `PASS_BASE_SAMPLE_INDEX` 0/7/14/21, dispatched indirectly from
SSBO 0 offset 48. `history_restir_reservoirTemporal`, `history_restir_primary`, `history_restir_prevSample`, and
`history_restir_prevHitNormal` retain previous-frame inputs; `transient_restir_reservoirTemporal`,
`transient_restir_primary`, `transient_restir_spatialInput`, and `transient_restir_pairwiseMISMetadata` connect the
current-frame stages. [
`GIReSTIRPairedSpatialShade`](../../shaders/pass/composite/GIReSTIRPairedSpatialShade.comp.glsl) copies the current
temporal reservoir and primary data to their fixed history tiles while performing the final current-frame reads. All
tile definitions live in [`shaders/shadesmith.json`](../../shaders/shadesmith.json).

Spatial shading writes provisional diffuse/specular results immediately. Neighbor selections that need finite-connection
visibility store the octahedral `resultY` direction, its hit distance, and the ratio blend (ratio specular and ReSTIR
weight) in `transient_restir_pairwiseMISMetadata`; each 16×16 tile then appends its
rays to SSBO 1 as one contiguous run ordered by world-direction octant and Morton position, counted by
`global_restirVisibilityRayCount` (reset in [`UpdateGlobalData`](../../shaders/pass/begin/UpdateGlobalData.comp.glsl)).
The trace pass launches over the screen-sized queue capacity, exits past that count, and replaces only provisional
results that fail the hybrid visibility test with zero diffuse and the ratio-only specular.

Specular is `mix(ratioSpec, restirSpec, roughness)`, with the linear GGX roughness of the center. The ratio resolve
runs over the center's and every same-plane paired pixel's temporal sample, across all spatial batches. Each sample
contributes its own-frame specular estimate `L·W·f_o` under the center material, capped by the sample's own target BRDF,
with weight `min(f_r / f_o, 1)`: `f_r` is the center's specular BRDF toward the sample hit and `f_o` the same BRDF in
the sample's own frame. It has no visibility or Jacobian term. The paired passes keep the weighted mean and weight sum in
`transient_ssgiSpecOut`, which is otherwise unused until spatial shading writes the final result.

## GI denoising

After ReSTIR shading, the pipeline runs:

| Order | Pass | Purpose |
| --- | --- | --- |
| 1 | [`GIDenoiserAccum`](../../shaders/pass/composite/GIDenoiserAccum.comp.glsl) | Temporal accumulation; updates `history_gi1`…`history_gi5` |
| 2 | [`GIDenoiserAntiFireFly`](../../shaders/pass/composite/GIDenoiserAntiFireFly.comp.glsl) | Optional anti-firefly pass |
| 3 | [`GIDenoiserGIMip`](../../shaders/pass/composite/GIDenoiserGIMip.comp.glsl) | Builds diffuse/specular mip inputs through indirect dispatch from SSBO 0 offset 16 |
| 4 | [`GIDenoiserHistoryFix`](../../shaders/pass/composite/GIDenoiserHistoryFix.comp.glsl) | Repairs low-confidence history |
| 5 | [`GIDenoiserBlur`](../../shaders/pass/composite/GIDenoiserBlur.comp.glsl), [`GIDenoiserPostBlur`](../../shaders/pass/composite/GIDenoiserPostBlur.comp.glsl) | Optional blur and post-blur passes |

Accum uses the fast-history alpha for luminance second moments and packs diffuse/specular M2 into `history_gi2.w`
and `history_gi3.w`. Reprojection moves each moment with its color history, including virtual-point reprojection for
specular. The first moment is the working-space luminance of accumulated fast color. `transient_gi_variance` stores
diffuse/specular variance in RG16F before anti-firefly, history fix, or blur. Invalid history resets with fast color.

HistoryFix filters variance with a 5×5 tent kernel (separable weights `[1, 2, 3, 2, 1]`, total weight 81). Screen
edges clamp to the nearest pixel and non-solid pixels contribute zero. The spatial filter only affects the current
blur guidance. M2 stays temporally accumulated. HistoryFix writes each lobe's noise factor
`1 − Y² × safeRcp(Y² + 0.05 × filteredVariance)`, with fast-history luminance `Y`, to `transient_gi_blurGuidance.zw`.
`SETTING_DEBUG_DENOISER` displays the diffuse or specular factor. Blur uses the factor to interpolate effective
filter history length toward one and relax specular hit-distance suppression. Geometry rejection continues to use
accumulated history and diffuse blur retains shadow protection.

Reprojection also depends on `history_viewZ`, historical/current view normals, geometry normals, edge masks, and
roughness. Tile lifetime and format changes belong in [
`shaders/shadesmith.json`](../../shaders/shadesmith.json), not only in samplers.

## Estimator contracts

- Screen intervals cover the visible ray before and after the voxel grid, plus the first four blocks from the primary inside the grid. A refined pixel-plane intersection competes with the first voxel hit. Each distance is relative to the original primary.
- An exhausted screen-only interval or unverified voxel traversal contributes zero with the original PDF. A completed miss queries the environment probe. Frozen-reference mode uses the sky.
- A verified voxel owner can use the current RC face. If it is unavailable, a confirmed hit pixel can supply reprojected diffuse history. A valid zero from RC wins. Screen-only endpoints contribute to the current frame and spatial reuse. Their history reservoir and primary are cleared at writeback.
- Positive distances are written as FP32 bits to the existing spatial-input tile before temporal reuse. The FP16 candidate channel stores the surface marker or termination state. Finite reconnections require verified coverage through the endpoint tolerance.
- RC faces count zero-radiance samples in M and in the control-variate weight but never select them, so a face can hold
  a valid estimate without a selected sample (`rc_reservoirValid` versus `rc_reservoirHasSample` in [
  `RadianceCache.glsl`](../../shaders/techniques/gi/RadianceCache.glsl)).
- A face estimate is the cosine-weighted mean incident radiance C_n. RC lookups and RC bounces shade it as uniform
  incidence, `(albedo * dielectric * (1 - F(NoV)) + E_spec(NoV)) * C_n` (`resampleMaterial_uniformIncidenceAlbedo` in [
  `ResampleMaterial.glsl`](../../shaders/techniques/gi/ResampleMaterial.glsl)), independent of the face reservoir's
  sample direction.

## Monte Carlo reference

`SETTING_GI_USE_REFERENCE` (Debug → ReSTIR GI) replaces the displayed GI with an FP32 running mean of the one-sample
estimate of the initial candidate, for measuring bias and variance of the sampler.

| Order | Pass | Purpose |
| --- | --- | --- |
| 1 | [`GIReferenceAccumulate`](../../shaders/pass/composite/GIReferenceAccumulate.comp.glsl) | Runs after voxel fallback and accumulates `L / q` shaded like the reuse output. `history_giReferenceDiff` and `history_giReferenceSpec` store bit-packed FP32 sums in RGBA32UI. Diffuse alpha holds squared luminance summed over samples and specular alpha holds sample count. It resets on startup or a view, projection, or camera-position change. |
| 2 | [`TranslucentBackComposite`](../../shaders/pass/composite/TranslucentBackComposite.glsl) | Reads the mean from the reference images instead of the denoised GI |

Modes: 1 full Li; 2 frozen Li, which drops the RC term at hits so the integrand does not change over time; 3 furnace,
which accumulates `cos / (pi q)` and must average to 1 on flat surfaces with normal mapping off. Reuse and denoising
still run but do not reach the screen. The accumulation assumes static time of day.

## Path guiding

`SETTING_GI_PATH_GUIDING` (off by default, requires the RC) gives part of the diffuse initial-candidate and RC update
techniques to two folded von Mises-Fisher lobes learned per RC face from the final ReSTIR samples. Code lives in [
`PathGuiding.glsl`](../../shaders/techniques/gi/PathGuiding.glsl); the sampler and mixture pdf are in [
`InitialSample.glsl`](../../shaders/techniques/gi/InitialSample.glsl) and [
`RadianceCacheUpdate.glsl`](../../shaders/techniques/gi/RadianceCacheUpdate.glsl).

RC fresh rays read the matching previous-side face statistics and apply the same decay and cap as [
`GIPathGuidePrepare`](../../shaders/pass/composite/GIPathGuidePrepare.comp.glsl) in registers before fitting the lobes.
At most half of the 256 technique bins are guided; the remaining bins use cosine sampling.
The fresh CV estimate is `Li * (cos(theta) / pi) / q`, and the fresh RIS weight includes the same proposal correction.
Reservoir radiance stays unweighted, so temporal CV, spatial cosine-measure reconnection, and M clamping keep their
existing contracts. Training still comes only from final screen-space ReSTIR samples. Faces without usable statistics
use cosine sampling with correction 1. Fixed debug lobes also apply to RC rays. RC still drops exhausted traces;
changing the proposal can change that rejection rate, so this does not make the complete RC estimator unbiased.

| Order | Pass | Purpose |
| --- | --- | --- |
| 1 | [`GIPathGuidePrepare`](../../shaders/pass/composite/GIPathGuidePrepare.comp.glsl) | After the RC update, same indirect face list: moves each face's statistics from its previous-side slot to its current slot with a 0.9 decay and a 256-sample cap |
| 2 | [`GIReSTIRInitalSampleHiZ`](../../shaders/pass/composite/GIReSTIRInitalSampleHiZ.comp.glsl) | Fits each lobe on read (at least 8 samples, mean resultant length at least 0.1, kappa at most 32); the fitted lobes share half of the diffuse technique bins in proportion to their sample counts |
| 3 | [`GIReSTIRPairedSpatialShade`](../../shaders/pass/composite/GIReSTIRPairedSpatialShade.comp.glsl), [`GIReSTIRSpatialReuseTrace`](../../shaders/pass/composite/GIReSTIRSpatialReuseTrace.comp.glsl) | Write one training record per pixel (final sample direction, kept with probability f_d / (f_d + f_s)); the trace pass drops records of occluded neighbor samples |
| 4 | [`GIPathGuideSplat`](../../shaders/pass/composite/GIPathGuideSplat.comp.glsl) | At quarter resolution, adds one rotating pixel per 4×4 tile to the nearer of its face's two online direction clusters with atomics (a direction with cosine below 0.5 to the first cluster seeds an empty second one); the result is used from the next frame |

Resources:

- SSBO 5 stores `pg_stats` after the RC indirection tables, active indices and counters. It uses one uvec4 per lobe, RC slot, and side (fixed-point direction sums and sample count), 32 B × 2 ×
  `SETTING_RC_POOL_SIZE` (16 MiB at the default pool), declared only when guiding is enabled.
- `transient_pathGuide_trainRecord` (RG32UI): shares an existing RG32UI atlas slot, so the atlas does not grow.
- GlobalData `pg_*Counter` fields, shown by `SETTING_DEBUG_VOXEL_COUNTER`.

`SETTING_DEBUG_PATH_GUIDE` 1–4 replace the learned lobe with fixed world-up lobes for sampler validation; 5 and 6 show
the learned lobe with the larger share and the coverage through Debug Output.

Limitations: two lobes per face still cannot represent more light directions or parallax inside a face, and pixels whose
face has no RC slot are not guided. A single lobe and a lobe re-aimed at the face's mean hit point were evaluated and
removed: the dual lobe matched or beat the single lobe in every scene and the hit-point lobe in all but one, at lower
cost than the latter. With screen-ray guiding only (+1.7% `composite_total`) the 2026-09-30 equal-time error reduction was 21% in
`flatroom-hard-lighting-720p`, 13% in `gnlxc-normal-1`, 11% in `night-gi-1`, and within ±3% in the other scenes; only
flatroom passes the 20% hard-scene gate, so the setting stays off by default.

## Settings

The **Terrain → ReSTIR GI** screen is generated by [the options DSL](../../scripts/options.main.kts).
It puts path guiding above the sample reuse and environment lighting groups.

- Path guiding: `SETTING_GI_PATH_GUIDING` (requires Radiance Cache).
- Sample reuse: `SETTING_GI_TEMPORAL_REUSE_LIMIT`, `SETTING_GI_TEMPORAL_BACKUP_SAMPLE`, `SETTING_GI_SPATIAL_REUSE`,
  `SETTING_GI_SPATIAL_REUSE_COUNT`, `SETTING_GI_DECORRELATE`.
- Environment lighting: `SETTING_GI_PROBE_FADE_START/END`, `SETTING_GI_MC_SKYLIGHT_ATTENUATION`.
- Debug → ReSTIR GI: `SETTING_GI_USE_REFERENCE`, `SETTING_DEBUG_PATH_GUIDE`, `SETTING_DEBUG_RC_MODE`,
  the denoiser variance and environment probe views, and GI statistics.
- Denoiser: spatial enable/sample counts, history lengths, fast-history clamping, anti-firefly, and
  history-fix weights.

The GI profile settings of interest for the active passes are spatial reuse count and denoiser sample counts. See the
[registration workflow](../development/generators.md#add-a-compute-pass-controlled-by-a-setting) for new settings.

## Maintenance invariants

- Change reservoir packing, MIS metadata, and all producers/consumers together.
- Temporal tiles must agree with current/previous jitter, camera transforms, and G-buffer semantics.
- Edge classification/dilation stays before reprojection and accumulation.
- A spatial batch-size change must update program thresholds, base indices, and the indirect queue layout together.
- The ratio-resolve producer in the paired passes, its read in spatial shading, and the trace-pass re-blend share the
  `transient_ssgiSpecOut` and provisional-record layouts and change together.
- Validate convergence, camera motion, disocclusion, screen edges, and history reset after setting changes.

## Measured tracing and voxel material changes, November 2026

A viewport-margined Hi-Z test rejects fully separated screen segments before marching. Voxel hits reproject history on a radiance-cache miss. Hit shading skips zero-contribution sun and moon evaluations. The setup pass publishes the directional model header with the two packed bounds. The pre-shadow clear snapshots each face’s alpha threshold in the same material record, allowing the shadow producer to skip atomic maxima already covered by that bound.

The bound belongs to the current material and face after its rotating clear. Shadow draws can only increase that unsigned alpha word, and the caller discards its previous value. The adjacent sprite-key update consumes the previous key from its own atomic maximum. Even a tied key enters the UV write. Keep that tie behavior when changing either layout. [Threshold snapshot](../../shaders/pass/begin/ClearVoxelData.comp.glsl) · [Shadow writer](../../shaders/pass/geometry/ShadowPass.vert.glsl)

Against `8ce1cf34c`, packaged shaders from `fd0ff43c6` saved 0.174 ms in the basilica, 0.304 ms with non-cube geometry, 0.213 ms at night and 0.097 ms in the mirror room at 720p. These are per-frame GPU savings across the measured GI stages, shared Hi-Z, early global update and both terrain-shadow draws on an RTX 3080 Ti. The [four-hour tracing measurements](../experiments/2026-11-27-gi-tracing-4h.md) include pass costs, full-package comparisons, per-ray validation and motion captures.

## Initial voxel model intersections, December 2026

At pack load, [setup22](../../shaders/pass/setup/ClearVoxelFaceTexcoords.comp.glsl) projects the model texture onto
three axes. The [interval table](../../shaders/techniques/voxel/VoxelQuadMasks.glsl) costs 1.6875 MiB. After the
directional boxes clip the model range, the [initial trace](../../shaders/techniques/voxel/VoxelAlphaTest.glsl)
uses three lookups to skip axis-aligned quads that cannot meet the ray segment. Surviving quads still take the
exact intersection and alpha tests. General quads and the visibility pass retain their previous tests.

Keep the bins closed at shared edges and extend the outside bins beyond the unit block. Pad the model-space
endpoints for floating-point projection. A clipped range can start anywhere in a 16-quad group. Shift in ones
for uncovered bits and test the rest of a long range explicitly. A zero-filled shift changed 1,172 results
on the non-cube fixture. Equal-distance hits still retry earlier indices first after alpha rejection.

At 720p on an RTX 3080 Ti, `3d771988c` saved 0.250 ms in the non-cube scene, 0.074 ms in the basilica and
0.076 ms at night against `b2fe9c483` across the measured GI and terrain-shadow stages. Treat the mirror
room as neutral. The [December experiment](../experiments/2026-12-17-voxel-tracing.md) includes the timing
boundary, reload cost, paired results, coverage limits and the same-frame hit and color checks.
