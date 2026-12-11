# Water, Caustics, and Translucency

Alpha Piscium separates translucent rasterization, reflection/refraction tracing, water scattering, and final
composition. Water and glass can therefore reuse the solid G-buffer and completed lighting while retaining layered depth
and volumetric results.

## Code map

| Path | Responsibility |
| --- | --- |
| [`shaders/pass/geometry/GBufferTranslucent.*.glsl`](../../shaders/pass/geometry/) | Water, transparent surface, weather, and particle raster |
| Root `gbuffers_water.*`, `gbuffers_hand_water.*`, and `dh_water.*` wrappers | Water-path wrappers |
| [`shaders/techniques/WaterWave.glsl`](../../shaders/techniques/WaterWave.glsl) | Shared water-wave normal/displacement calculations |
| [`shaders/util/Translucent.glsl`](../../shaders/util/Translucent.glsl) | Shared translucent data and composition logic |
| [`CausticsPhotonTrace`](../../shaders/pass/composite/CausticsPhotonTrace.comp.glsl), [`CausticsRemap`](../../shaders/pass/composite/CausticsRemap.comp.glsl) | Screen-space caustics generation |
| [`EpipolarScatteringWater`](../../shaders/pass/composite/EpipolarScatteringWater.comp.glsl) | Water epipolar scattering |
| [`TranslucentBackComposite`](../../shaders/pass/composite/TranslucentBackComposite.glsl), [`TranslucentSST`](../../shaders/pass/composite/TranslucentSST.glsl), [`TranslucentComposite`](../../shaders/pass/composite/TranslucentComposite.glsl) | Back-layer composition, translucent tracing, and final composition |
| [`techniques/atmospherics/water/`](../../shaders/techniques/atmospherics/water/) | Underwater-scattering constants and epipolar implementation |

## Geometry and resources

Translucent geometry writes its packed G-buffer to `colortex11/12`, transmittance to `colortex14`, and CSR R32F-atlas
near/far depth instead of replacing solid lighting immediately. [
`TranslucentSST`](../../shaders/pass/composite/TranslucentSST.glsl) later writes the following reflection/refraction
tiles consumed by final composition; tile format and lifetime are owned by [
`shaders/shadesmith.json`](../../shaders/shadesmith.json):

- `transient_translucentReflection` and `transient_translucentRefraction`.
- `transient_translucentZLayer1/2/3`.
- `transient_lmCoord` and `transient_shadow`.
- `transient_caustics_input`, `transient_caustics_final`, and `transient_screenPixelSize`.

Water waves use the custom `usam_waveNoise` (2048×2048 R16) and `usam_waveHFCurl` (512×512 RG16_SNORM) textures declared
in [`scripts/shaders.properties`](../../scripts/shaders.properties). The water shadow variant and [
`EvaluateShadowWaterNormal`](../../shaders/pass/shadowcomp/EvaluateShadowWaterNormal.glsl) provide the later
water-shadow normal.

## Caustics

When `SETTING_WATER_CAUSTICS` is enabled:

| Order | Pass | Purpose |
| --- | --- | --- |
| 1 | [`EvaluateScreenPixelSize`](../../shaders/pass/composite/EvaluateScreenPixelSize.comp.glsl) | Estimates the trace footprint |
| 2 | [`CausticsPhotonTrace`](../../shaders/pass/composite/CausticsPhotonTrace.comp.glsl) | Generates photon contribution from the water surface and lighting conditions |
| 3 | [`CausticsRemap`](../../shaders/pass/composite/CausticsRemap.comp.glsl) | Remaps the input to `transient_caustics_final` for later lighting and volume passes |

All three programs are disabled together when the setting is off.

### 2026-12-10 焦散／SSS 接收滤波与 SPD 金字塔暂停记录

用户决定暂时搁置焦散／SSS 接收滤波降噪和 SPD 金字塔，原话为「sss/焦散降噪和spd暂时搁置」。两条线仅在用户明确要求重启时恢复。暂停期间不定时复查，不安排 GPU 作业。保留 AP-5、AP-17、AP-19、AP-20 的本地检出、分支和已封存证据。

#### 已有结论与证据

运行路径相对于主检出 `I:/code/mcshaders/Alpha-Piscium`。

| 项目 | 结论 | 检出、修订与证据 |
| --- | --- | --- |
| 加宽递归档 | 已在 `origin/2.2/dev@e51045a7`。 | AP-17 `2.2/caustics-pyramid-wider@e51045a7e`。加宽试验见 `.vela/local/runs/916f7344-d31f-4af6-a882-1c1e5d168b02/report.md`，此前滤波试点见 `.vela/local/runs/d374fb64-4846-44ec-9c65-1212198dca9b/report.md`。 |
| 自写紧凑版 | 技术复验通过。森林和河床 1080p／1440p 的配对结果中，所测链路比加宽版每帧省 0.234–0.445 ms。是否进入 `2.2/dev` 取决于观感，现已搁置。 | AP-5 `2.2/exp/receiver-filter-compact-trial@71f3a97ff`。复验与画面对照见 `.vela/local/runs/1f974c4f-955b-4741-9e08-24630b5762ed/report.md`。 |
| 两级 SPD 适配 | 实机滤波链比自写两级慢约 0.005–0.010 ms。保留自写两级。 | AP-19 `2.2/exp/receiver-guided-spd-pyramid@9bf62179c`。实机对照见 `.vela/local/runs/85887165-55cd-4e93-badf-dcac86ab58a4/summary.md`。 |
| 更深 SPD 金字塔 | 返工扩到 2–6 级和半径 0–4 档。全部级数与档位组合通过编译，实机比较了其中十组配置。默认级数和半径待定。 | AP-20 `2.2/exp/receiver-spd-deeper@856779475`，实测着色器修订 `898f3dc0a`。代价与画面观察见 `.vela/local/runs/996f3f42-8ac7-4f82-b3db-62f6c2bc99bf/report.md`。 |

<!-- vela:evidence {"run":"1f974c4f-955b-4741-9e08-24630b5762ed","path":"report.md"} -->
<!-- vela:evidence {"run":"85887165-55cd-4e93-badf-dcac86ab58a4","path":"summary.md"} -->
<!-- vela:evidence {"run":"996f3f42-8ac7-4f82-b3db-62f6c2bc99bf","path":"report.md"} -->

#### 未决项

- 紧凑版的观感取舍及是否进入 `2.2/dev`，沿用上表 AP-5 的复验原件。
- SPD 的默认级数和半径，沿用上表 AP-19 和 AP-20 的实机对照。
- 稀疏光子暗区颗粒，尚未立项，现有代码尚未为此修改。水下焦散在光子稀疏的暗区颗粒很重，亮纹区正常。用户截图在 [AP · 项目讨论](t3-thread://v2/f177d674-fd39-42e2-800d-0172ae75cc9c/import:codex:01a227f0-fedf-77a0-8468-4e5c31a7e04b)。

##### 稀疏光子暗区颗粒

接收滤波的采样权重由空间、深度和法线三项相乘，亮度不参与。[`CausticsPhotonTrace.comp.glsl`](../../shaders/pass/composite/CausticsPhotonTrace.comp.glsl) 每帧把一个阴影贴图纹素的光子面积贡献写入单个屏幕像素，因此稀疏暗区的大多数像素没有光子。接收滤波的范围也不随光子密度变化。[`ReceiverFilter.comp.glsl`](../../shaders/pass/composite/ReceiverFilter.comp.glsl) 的 `blend` 使用固定的细粗层混合基准，SPD 试验分支的 `receiverCoarseWeight()` 使用按均匀输入拟合的档位常数。

数据来自封存的岸线输入 `.vela/local/runs/d4326ab5-378c-4f44-9fd1-ae32a166e054/visual-shore/a-raw.bin`，为 1280×720 中截取的 384×288 区域。该运行的 A 臂使用 AP-5 `2.2/exp/receiver-filter-compact-trial@71f3a97ff`。按 15×15 邻域的局部均值分档，变异系数包含真实焦散纹理造成的波动。

| 15×15 局部均值 | 像素数 | 无光子占比 | 变异系数 |
| --- | ---: | ---: | ---: |
| 低于 0.25 | 7,324 | 80.6% | 2.56 |
| 0.75–1.0 | 18,279 | 3.4% | 0.48 |

<!-- vela:evidence {"run":"d4326ab5-378c-4f44-9fd1-ae32a166e054","path":"visual-shore/a-raw.bin"} -->

待验证方案是在追踪阶段原子累加面积贡献的同时累加光子数，降采样时逐级向下汇总计数，重建时根据细层 3×3 邻域的光子数选择细层或更粗层，替代固定混合常数。该方案尚未实现或验证。若用户要求恢复，验收需比较暗档变异系数、亮纹峰值和深度台阶漏光，再测 1080p 与 1440p 的 GPU 时间。

### Receiver filtering pilot on 2.2

The local candidate at `8dc11cc60` exposes the original PCSS caustic sampling, a 3×3 bilateral filter, and a two-level receiver pyramid in Water settings. The filter preserves the per-shadow-sample water-depth response at the receiver. Only the filtered coloured SSS term enters the direct composite. Both variants kept the stone beside backlit leaves free of SSS and retained the submerged-leaf contribution once across 21,466 jointly eligible pixels.

On the 720p RTX 3080 Ti shoreline, the local filter added 0.07–0.15 ms of whole-frame GPU 3D engine time and the pyramid added 0.16–0.24 ms against `1463f4be5`, across the two run orders. The pyramid reduced short-term leaf brightness variation the most. It also widened flat-bed caustic peaks from 10.9 to 14.0 pixels in the matched scan profiles. The original sampling produced the smoothest shoreline when TAA was disabled. Mode 0 remains the starting point for the trial. Release inclusion and preferred radius await visual review.

<!-- vela:evidence {"run":"d374fb64-4846-44ec-9c65-1212198dca9b","path":"report.md"} -->
<!-- vela:evidence {"run":"d374fb64-4846-44ec-9c65-1212198dca9b","path":"real-detail.png"} -->
<!-- vela:evidence {"run":"d374fb64-4846-44ec-9c65-1212198dca9b","path":"caustics-sss-pilot.zip"} -->
<!-- vela:evidence {"run":"d374fb64-4846-44ec-9c65-1212198dca9b","path":"evidence.zip"} -->

### Wider caustics filter for the 2.2 trial

The Dump Forest feedback focused on fine photon noise over the water-covered floor. The local candidate at `2a0ba3ae` defaults to recursive mode 2. Its half-resolution reconstruction reads 5×5 quarter-resolution photon samples, with a wider Gaussian and a larger distance-scaled coarse weight. The leaf-scattering kernel retains its original 3×3 taps. The trial uses the original photon producer.

The wider filter removed an additional 45% of the high-frequency standard deviation in the controlled noisy plane. A two-pixel test streak widened to four pixels at half maximum, with a 0.1% change in integrated excess over background. GPU views at the same Dump Forest camera include TAA off and on, alongside a separate flat-bed control. The brighter streaks remain visible and their peaks soften.

<!-- vela:evidence {"run":"916f7344-d31f-4af6-a882-1c1e5d168b02","path":"report.md"} -->
<!-- vela:evidence {"run":"916f7344-d31f-4af6-a882-1c1e5d168b02","path":"comparison.png"} -->
<!-- vela:evidence {"run":"916f7344-d31f-4af6-a882-1c1e5d168b02","path":"caustics-pyramid-wider-2a0ba3ae0.zip"} -->

## Volumetrics and final composition

Air and water finish before the translucent back composite. With spatial GI denoising enabled, they share dispatch
slots with the corresponding blur passes. The [pipeline overview](pipeline.md) shows this dependency.

| Order | Pass | Purpose |
| --- | --- | --- |
| 1 | [`EpipolarScatteringAir`](../../shaders/pass/composite/EpipolarScatteringAir.comp.glsl) | Resolves air volumetrics |
| 2 | [`EpipolarScatteringWater`](../../shaders/pass/composite/EpipolarScatteringWater.comp.glsl) | Evaluates underwater and through-water paths |
| 3 | [`TranslucentBackComposite`](../../shaders/pass/composite/TranslucentBackComposite.glsl) | Captures the lit scene and volumes behind translucent surfaces |
| 4 | [`TranslucentSST`](../../shaders/pass/composite/TranslucentSST.glsl) | Resolves reflection and refraction against current screen and voxel geometry |
| 5 | [`TranslucentComposite`](../../shaders/pass/composite/TranslucentComposite.glsl) | Uses layered Z, material absorption, reflection, and refraction to update the main color |

## Secondary rays in 2.2

The port of `2.0/voxel-translucent-trace@0703539aa` uses the nearest certified surface along each sampled direction.
A matching screen sample reads completed opaque lighting from `transient_translucentHitRadiance` before camera-volume
composition. An offscreen voxel uses the opaque material, direct light, emission and matching RC entry. The
material index must address the atlas face table and all three packed PBR lookups before either cube or model
intersection. Shadow rasterization applies the same check before writing face coordinates. Water and glass retain
the sampled microfacet direction and reject self-intersection at the emitting cell.

A completed air miss uses the directional sky. A ray remaining in water approaches the local homogeneous
in-scattering source. The water segment ends at the traced surface or at a second visible water crossing
verified against its sampled elevation. Offscreen secondary water boundaries have no depth sample.
Total internal reflection reserves a negative transmission alpha. The eye-to-interface volumes are applied in
front composition after combining reflection and transmission. Registered outputs use render texels inside
output-resolution atlas tiles.
[Tracing](../../shaders/pass/composite/TranslucentSST.glsl) · [Composition](../../shaders/pass/composite/TranslucentComposite.glsl)

On Iris 1.10.6-vibris.2, the 67% glass fixture hit the hidden bridge pillar at 7.84 blocks along a ray whose
screen continuation reached the sea lantern at 19.11 blocks. Native-resolution underwater readback distinguished
total internal reflection from exhausted traversal. The RC dispatch matched the active face count in both native views.

The packaged shader revision is `028e68dac`. On the 720p pool view with RC enabled, the four baseline/candidate
arms measured 9.574 to 10.063 ms per frame across the instrumented GPU stages (+0.488 ms). The reflection and
transmission program accounted for +0.427 ms. Official Iris 1.10.4 loaded the same ZIP at native and 67% scale
with RC on and off respectively. Both history tiles returned finite values on frames 90 and 91.

<!-- vela:evidence {"run":"a4914da5-2a63-43a1-a8e2-6a3ca6d086b4","path":"report.md"} -->

### Integration with the separate first-person receiver

The combined shader revision `c16462305` shares one surface trace between water, glass, world GI and hand incident
lighting. At the 720p pool view its instrumented GPU stages averaged 10.079 ms against 9.786 ms for the hand-layer
baseline `b437239a`. The world depth under the raised shield tracked the riverbed within 0.000001 blocks at native and
67% scale on Iris 1.10.6-vibris.2. Official Iris 1.10.4 falls back before rendering both the combined pack and the
hand-layer baseline. Its framebuffer allocator rejects color attachment 19 with a limit of 16. The 1.10.4 result
above applies to the independent water package.

<!-- vela:evidence {"run":"5ddfa9ff-edac-47b2-8e5b-6e18b8cc7e49","path":"report.md"} -->

## Settings

| Category | Settings |
| --- | --- |
| Surface | Water roughness, wave frequency/speed, and normal scale |
| Parallax | Enable, strength, and linear/secant steps |
| Refraction/caustics | Refraction approximation and `SETTING_WATER_CAUSTICS` |
| Medium | Water scattering RGB/multiplier, absorption RGB/multiplier, and refraction-approximation contrast |
| Shadow/volume | Light-shaft softness, water-shadow samples, and sample-pool size |
| General translucent materials | Roughness reduction/min/max and absorption saturation/gamma/alpha curve/multiplier |

These settings are declared in the Terrain and Atmospherics water screens of [
`scripts/options.main.kts`](../../scripts/options.main.kts).

## Maintenance invariants

- Change layered-Z ordering, clears, and reads together.
- Keep reflection/refraction alpha and packing identical between geometry and composition.
- Preserve consistent path-length units for water absorption and scattering; do not hide errors with clamps.
- Keep the caustics program group enabled/disabled as one feature.
- Test above/below water, both sides of the surface, hand water, DH water, overlapping glass, and medium-boundary
  crossings.
