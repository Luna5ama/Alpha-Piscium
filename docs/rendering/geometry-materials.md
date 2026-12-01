# Geometry, G-buffer, and Materials

The geometry stage converts Minecraft, Distant Horizons, and optional Voxy draws into the unified surface data consumed
by later compute passes. Root Iris wrappers select macros/includes; the real entry shaders live under [
`shaders/pass/geometry/`](../../shaders/pass/geometry/).

## Entry points

| Path | Responsibility |
| --- | --- |
| [`GBufferSolid.vert.glsl`](../../shaders/pass/geometry/GBufferSolid.vert.glsl), [`GBufferSolid.frag.glsl`](../../shaders/pass/geometry/GBufferSolid.frag.glsl) | Solid and cutout terrain, entities, hand, blocks, and particles |
| [`GBufferTranslucent.vert.glsl`](../../shaders/pass/geometry/GBufferTranslucent.vert.glsl), [`GBufferTranslucent.frag.glsl`](../../shaders/pass/geometry/GBufferTranslucent.frag.glsl) | Water, translucent particles, and active transparent surfaces; weather is currently NOOP |
| [`ShadowPass.vert/geom/frag.glsl`](../../shaders/pass/geometry/) | Shadow-map geometry; see [Shadows](shadows.md) |
| Root [`gbuffers_*.vsh/.fsh`](../../shaders/) | Thin wrappers from Iris program names to solid, translucent, or explicit NOOP implementations |
| [`dh_terrain.*`](../../shaders/), [`dh_water.*`](../../shaders/), [`dh_shadow.*`](../../shaders/) | Distant Horizons entry points |
| [`voxy_opaque.glsl`](../../shaders/voxy_opaque.glsl), [`voxy_translucent.glsl`](../../shaders/voxy_translucent.glsl), [`voxy.json`](../../shaders/voxy.json) | Implements `voxy_emitFragment`, writes `colortex16/17/18`, then merges in [`VoxyMerge`](../../shaders/pass/composite/VoxyMerge.glsl) |

Do not duplicate material logic in every root wrapper. Add a draw category through the existing macro branches and
shared geometry pass.

## Material path

| File | Contents |
| --- | --- |
| [`shaders/util/Material.glsl`](../../shaders/util/Material.glsl) | Unified material structure and accessors |
| [`MaterialIDConst.glsl`](../../shaders/util/MaterialIDConst.glsl) | Material ID constants used by shaders |
| [`HardcodedPBR.glsl`](../../shaders/util/HardcodedPBR.glsl) | Decodes project material parameters from `usam_pbrLUT0` |
| [`GBufferData.glsl`](../../shaders/util/GBufferData.glsl) | G-buffer packing, unpacking, and shared reads |
| [`shaders/util/BSDF.glsl`](../../shaders/util/BSDF.glsl), [`Fresnel.glsl`](../../shaders/util/Fresnel.glsl); [`shaders/techniques/Lighting.glsl`](../../shaders/techniques/Lighting.glsl) | Shared BSDF and lighting functions for later direct/GI shading |
| [`block.properties`](../../shaders/block.properties) | Minecraft block ID to project material/emissive classification |
| [`item.properties`](../../shaders/item.properties) | Currently only `item.0=air` for held-item/empty-hand ID handling |

The solid fragment samples base texture and available LabPBR normal/specular data, receives light-map coordinates, and
packs raw surface data. Shading paths normally unpack [`GBufferData`](../../shaders/util/GBufferData.glsl) and use
`material_decode` to select the built-in or LabPBR path. Some edge/classification paths read packed fields directly
for performance.

## 树叶与草的覆盖率

2.1 原生 TAA 和超分默认保住叶簇、草簇透出背景的比例及主要孔洞的形状。移动时最细的叶缘可以略软。高采样参考沿用正常游玩的材质过滤、alpha 裁切和纹理采样足迹，在同一时刻、同一视角取多个亚像素样本。截图模式会把纹理导数置零，并跳过随 mip 变化的阈值抖动。[地形 cutout 入口](../../shaders/gbuffers_terrain_cutout.fsh) · [材质采样与裁切](../../shaders/pass/geometry/GBufferSolid.frag.glsl#L51-L103)

**现有做法。** 2026 年 1 月 25 日的版本开始按屏幕像素取蓝噪声来扰动裁切阈值。次日短暂试过随帧轮换，最后在 `Leaves tweak` 里固定取第 0 层，并让阈值分布随 mip 层级变化，用来调远处树叶的疏密。2.1 的普通渲染路径把阈值限制在 `alphaTestRef` 与 1 之间，完全不透明的样本能通过。过滤后 alpha 已低于参考阈值的样本会在所有噪声取值下被裁掉。`2.0/fsr3@b72a8b5fd` 仍用旧的加法阈值，在部分 `alphaTestRef` 下会超过 1。对照原型中的亮点时，单独检查这种裁切漏孔和 GI 残噪。[引入抖动](https://github.com/Luna5ama/Alpha-Piscium/commit/0b8b65ba5f543a4f633de1837c443fbca40ac478) · [固定空间图案](https://github.com/Luna5ama/Alpha-Piscium/commit/e800d8751b47e4d7619bea41bdb968403100f4cb) · [修复不透明处的亮点](https://github.com/Luna5ama/Alpha-Piscium/commit/2d76ac8b5cc70a9a64f7064004a1aeb3f8558308) · [FSR 原型的阈值](https://github.com/Luna5ama/Alpha-Piscium/blob/b72a8b5fddeb2e52ea20a2c36eb16e0c30b0661b/shaders/pass/geometry/GBufferSolid.frag.glsl#L92-L101)

**同一屏幕像素上的两层叶片。** 在 `d2c4aed21` 所用的 128×128 R8 蓝噪声第 0 层上，取 `LOD=1`、`alphaTestRef=0.5`、过滤后 `alpha=0.5625`。按 shader 的阈值计算，一层通过 8194/16384 个位置。叠上参数相同的第二层，两层查询相同的屏幕坐标，合起来仍覆盖这 8194 个位置。若两层孔洞相互独立，同样单层覆盖率的期望联合覆盖约为 75%。这个算例检验阈值相关性，真实树冠的疏密以参考画面为准。[噪声读取](../../shaders/util/Rand.glsl#L21-L23) · [纹理与格式](../../scripts/shaders.properties#L38)

**实现对照。** 保留现有单层阈值曲线，以屏幕空间蓝噪声为基线，先试叶片局部坐标或贴图坐标上的稳定种子，让不同方块、叶面各自取样。噪声网格随像素覆盖的纹理范围选尺度，跨尺度过渡时保持阈值分布。实现时用一层叶面、多层错开的叶面和能看见天空的树冠核对单层疏密、层间孔洞及慢移时图案是否贴着叶面，按已定画面目标选取。若单层覆盖率本身已随 mip 偏离参考，再比较保覆盖率的 alpha mip 或阈值校准。[Wyman 与 McGuire 的 Hashed Alpha Testing](https://research.nvidia.com/labs/rtr/publication/wyman2017hashed/) · [Castaño 的 alpha mip 覆盖率校准](https://www.the-witness.net/news/2010/09/computing-alpha-mipmaps/)

## Main frame resources

Raster first writes three solid G-buffer attachments:

- `colortex8` / `usam_gbufferSolidData1` (RGBA32UI): packed geometry normal/tangent, PBR specular, shading normal,
  light-map coordinates, and material ID.
- `colortex9` / `usam_gbufferSolidData2` (R32UI): packed albedo and hand/bitangent/PBR flags.
- `colortex10` / `usam_gbufferSolidViewZ` (R32F): solid view-Z.

Format-reference comments and clear flags live in [`shaders/base/Configs.glsl`](../../shaders/base/Configs.glsl),
sampler aliases live in [`shaders/base/Textures.glsl`](../../shaders/base/Textures.glsl), and pack/unpack logic lives
in [`shaders/util/GBufferData.glsl`](../../shaders/util/GBufferData.glsl).

Later compute derives these screen tiles from the G-buffer:

- `transient_lmCoord`: light-map coordinates.
- `transient_geomViewNormal`, `transient_viewNormal`, and their histories: geometry and shading normals.
- `transient_solidAlbedo`: working-space albedo and emissive; exposure currently reads its A-channel emissive value.
- `transient_specularPBRData`: R is `sqrt(roughness)` and G is the dielectric flag; `history_roughness` stores temporal
  roughness.
- `history_viewZ`: depth history used by reprojection. `history_avgViewZ` is currently retained only in tile
  configuration; no active pass reads or writes it.

These are compute-derived tiles, not the raster attachments themselves. Their formats and lifetimes are owned by [
`shaders/shadesmith.json`](../../shaders/shadesmith.json); producers and consumers must change with the tile
declaration.

## Pipeline integration

| Order | Stage / pass | Purpose |
| --- | --- | --- |
| 1 | `begin` | Updates current/previous camera, jitter, and global state |
| 2 | Shadow geometry | Prepares direct-light visibility |
| 3 | Solid geometry; [`VoxyMerge`](../../shaders/pass/composite/VoxyMerge.glsl) | Writes surface data and optionally merges Voxy data |
| 4 | Translucent geometry; [`TranslucentSST`](../../shaders/pass/composite/TranslucentSST.glsl) | Writes its G-buffer, transmittance, and near/far depth; later produces reflection/refraction |
| 5 | [`HiZGen`](../../shaders/pass/composite/HiZGen.csh), [`GIDenoiserEdgeClassificationAndVolumetricsDepthLayers`](../../shaders/pass/composite/GIDenoiserEdgeClassificationAndVolumetricsDepthLayers.comp.glsl), [`ShadowSampleSetup`](../../shaders/pass/composite/ShadowSampleSetup.comp.glsl), [`GIDenoiserEdgeDilation`](../../shaders/pass/composite/GIDenoiserEdgeDilation.comp.glsl), [`ShadowSampleSSS`](../../shaders/pass/composite/ShadowSampleSSS.comp.glsl), [`ShadowSample`](../../shaders/pass/composite/ShadowSample.comp.glsl), [`DirectLighting`](../../shaders/pass/composite/DirectLighting.glsl), [`GIReSTIRInitalSampleHiZ`](../../shaders/pass/composite/GIReSTIRInitalSampleHiZ.comp.glsl) | Builds Hi-Z and edge/depth layers, sets up/dilates shadow data, filters shadows, evaluates direct lighting, and starts GI |

## Settings

Material settings live in the Terrain screens of [`scripts/options.main.kts`](../../scripts/options.main.kts):

- PBR mode: `SETTING_PBR_MATERIAL`.
- Normal mapping: `SETTING_NORMAL_MAPPING`, `SETTING_NORMAL_MAPPING_STRENGTH`, `SETTING_TBN_PACKING`.
- BRDF limits: minimum F0, solid/water/translucent roughness, and maximum specular luminance.
- Emissive: global/particle/entity strength and the emissive curve. Fire/lava temperature controls are currently
  declared only in options/UI; no current shader reads those two macros.
- SSS: sample count, diffuse range, and depth range.

## First-person emissive brightness after a hotbar change

On the AP-13 trial ZIP (shader revision `24475d7b`) and native `2.1/dev` at `22226662`, selecting a sea lantern or torch from dirt produced a bright white held item. Reloading the pack with the item already in hand provided its normal reference. Both items retained the expected LabPBR emission bytes in the hand G-buffer. Direct lighting stayed close across the pair.

The first spatial ReSTIR pass excludes hand receivers. The spatial shading pass uses a nonzero metadata Z word to decide whether it can consume the pairwise state and specular ratio. When the hand covered a previously shaded pixel, skipping its write let old scratch data satisfy that validity check. In a 52 by 45 torch region, all 2,340 Z words were nonzero after the first spatial pass. The denoised specular green median reached 20,272 after switching and 0.158 after reloading. The first large difference in the composed scene color appeared when `composite41` added GI. The sampled floating-point lighting and composed RGB values were finite.

Revision `ea38f3bc` invalidates pairwise metadata when pass zero skips a hand pixel. The same probe found zero nonzero Z words. On native 2.1 at fixed camera EV −8, the sea lantern's median scene-linear green after GI was 14,056 on the broken switch and 147.375 on reload. Three repaired switches yielded 147.625–147.875 against 147.625 on reload. The torch measured 1,050 and 5.191 before repair, then 5.246–5.254 across three switches against 5.188 on reload. Dirt measured 12.0 after switching back and 11.930 on reload. A separate wall crop had a median display code of 12 in all six repaired emitter switches.

The test used the dedicated Minecraft 1.21.11 instance, Iris `1.10.6-vibris.3`, Vibris `0.1.0-alpha.2`, SPBR-21, Ultra, SDR and native 1920×1080 at the `ap13-feedback-wall` preset in Dump Forest. The AP-13 candidate was also checked with the default auto exposure and with EV −8. The run contains unmodified full screenshots, window-recorded equip animations, stage-specific raw readbacks with their receipts, pack hashes and the ZIP actually loaded. See the native and AP-13 measurements in `verification.json`.

The distribution pack must retain the spatial reuse pass index in each of the four Iris programs. Pass zero clears metadata for a hand pixel. Later passes read their own reuse textures and keep the accumulated metadata. Check the packaged entries as well as the source wrappers when changing the generator.

### Rerun on native 2.1

Changes to the hand flags, spatial reuse or GI composition exercise this case. In the dedicated 1.21.11 instance use the preset and settings above with manual EV −8. In a single uninterrupted equip sequence select dirt (slot 4), switch to sea lantern (3), wait for the hand to settle and capture. Reload the same candidate while still holding it and capture again. Repeat from dirt for the torch (1). The switched arm must retain the previous slot's history until the readback. Keep one successful Vibris job receipt per capture.

In each job request three same-frame binary texture reads in the OpenGL region `(1660, 90, 130, 110)`. Read `colortex8` and `colortex9` after `composite/composite13`, then `colortex0` after `composite/composite41`. Use the source commit actually loaded. The [checker](../../scripts/test/held_emitter_switch.py) reads the original artifact paths, files copied alongside their receipt, or the job archive under `raw/<result_manifest_id>/`. It verifies the byte count and SHA-256 from the receipt. Run it from the checkout with Python and NumPy.

```text
python scripts/test/held_emitter_switch.py --candidate FULL_COMMIT --lantern SWITCH_RECEIPT RELOAD_RECEIPT --torch SWITCH_RECEIPT RELOAD_RECEIPT
```

For an experiment checkout that predates this checker, pipe `git show 2.1/dev:scripts/test/held_emitter_switch.py` to `python -` with the same arguments. Use the experiment's loaded commit for `--candidate`.

The probe checks the equipped SPBR-21 material and compares the hand's median scene-linear green with the same emitter after reload. This fixture allows 10% deviation. Repaired repeats differed by up to 1.28% and both original failures exceeded 90× their references. Exit codes are 0 for pass, 1 for a reproduced rendering failure and 2 when the native wall case cannot be evaluated. If pass bindings or the resource pack change, re-establish the probe on the same visible behavior. The compact original receipts and three required textures per capture are in the evidence archive. With the archive unpacked, the old native prefixes are `devls/devlr` and `devts/devtr`; the repaired prefixes are `nfl1/nflr` and `nft1/nftr`. Each takes the suffix `-receipt.json`.

Four matched captures from another preset report their measured deviations and return 2 for the native wall case. AP-13 candidate `ac768a68` used the isolated `sr6750-ap13-feedback-wall` save at the same pose and manual EV −8. The sea lantern read 148.375 after switching and 144.375 after reload (2.77%). The torch read 4.94921875 and 4.9296875 (0.40%). Run `6750fe72-2f45-409e-b2dd-83cf0097157e` contains the four receipts under `slots-ac768a68-{lantern,lantern-reload,torch,torch-reload}`. Its foliage and motion acceptance belongs to the [temporal reconstruction topic](temporal-reconstruction.md).

<!-- vela:evidence {"run":"798cb6ab-91d5-4500-8ba4-440837b00837","path":"held-emitter-regression.zip"} -->

<!-- vela:evidence {"run":"798cb6ab-91d5-4500-8ba4-440837b00837","path":"preflight.json"} -->
<!-- vela:evidence {"run":"798cb6ab-91d5-4500-8ba4-440837b00837","path":"fixture.json"} -->
<!-- vela:evidence {"run":"798cb6ab-91d5-4500-8ba4-440837b00837","path":"verification.json"} -->
<!-- vela:evidence {"run":"798cb6ab-91d5-4500-8ba4-440837b00837","path":"comparison.png"} -->
<!-- vela:evidence {"run":"798cb6ab-91d5-4500-8ba4-440837b00837","path":"switch-frames.png"} -->
<!-- vela:evidence {"run":"798cb6ab-91d5-4500-8ba4-440837b00837","path":"AP-2.1-hand-ea38f3bc.zip"} -->

## Maintenance invariants

- Change G-buffer bit layout, writers, and every reader together.
- Keep geometry normals distinct from shading normals; denoiser edge/history explicitly depend on both.
- Extend existing material IDs/rules instead of creating a one-block shading path.
- Test block, entity, held-item, and distant paths after [`block.properties`](../../shaders/block.properties)/[
  `item.properties`](../../shaders/item.properties) mapping changes.
- Validate vanilla terrain, modded smooth normals, and LabPBR normal maps after TBN packing changes.

## Whole-block biome tint for 2.0 voxel GI

At pack revision `140ddfa8`, generated with Shadesmith `2fbd19f`, initial GI and the radiance cache multiply the voxel atlas RGB by the same terrain-vertex tint before material decoding. This also colours a grass block's dirt sides. The mesh already supplies this colour to visible terrain. Group 0 is neutral. Grass, biome foliage, spruce, birch and dry foliage have separate histories. Palette estimates are local to the observed geometry, so biome boundaries can produce a mixture.

The 1.10.4 Iris diagnostic at 1280 × 720 followed a grass dirt-side texel through both biome settings. The source RGB was (0.7255, 0.5216, 0.3608). Initial GI received (0.4125, 0.3866, 0.1259) on plains and (0.4097, 0.2639, 0.1089) on badlands. The RC and initial-sample readbacks also confirmed foliage multiplication and neutral stone. The sampled visible G-buffer colours matched the baseline byte for byte in both frame phases. Across 748 reduction dispatches the largest colour error against the direct-seed and 0.9/0.1 update was below 9e-8. An empty Nether palette returned white and reseeded after returning to the Overworld. In a second run that stayed in the Overworld, both valid tints held every RGB component and the validity bit across 108 consecutive frames without samples, then resumed updates on returning to the fixture.

Regenerate the 2.0 material inputs with Minecraft 26.2 in a staging directory. Check block IDs, quad data and the two unchanged LUTs before taking the material flags. The branch owns additional optimizations in its production model tracer. In the 720p matched product test, the largest paired delta of the shadow group or palette reduction was +0.0041 ms. Initial GI varied by −0.0015/+0.0404 ms on plains and +0.0102/+0.0082 ms on badlands. The separate old-Iris game actually used WDDM Normal. The downstream timing sentinel differed by −0.0010 ms in both orders. The report preserves the frame timings and background samples.

<!-- vela:evidence {"run":"12381471-b0c9-4a36-9a0b-8a8e945a6899","path":"verified.md"} -->

<!-- vela:evidence {"run":"12381471-b0c9-4a36-9a0b-8a8e945a6899","path":"voxel-biome-tint-evidence.zip"} -->

<a id="leaf-highlight-turn"></a>

## Leaf highlights during a camera turn in 2.0

Rerun this scene when changing cutout foliage, its direct lighting, material normals or the temporal processing of highlights. The user saw the same leaf faces flash while turning in place. Compare the right canopy through the turn, hold, reversal and final stop. The original failure switches bright interior surfaces off and back on within a few frames. Watch the same surfaces through motion and look for a loss of normal highlight detail. The later fix is a comparison candidate until its appearance is accepted.

From the version checkout run `python scripts/test/leaf_highlight_turn.py <candidate-commit>` and pass the emitted JSON to `vibris_run_actions`. Wait for the job, check its loaded source and 60 actual poses, then compare the sequence with the reference or replay a comparison revision the same way. The [request generator](../../scripts/test/leaf_highlight_turn.py) runs one source per job with 144 warmup frames. The preset `ap-leaf-turn-4605290f` uses the isolated QA copy of Dump Forest, player position (−88.534731, 64, 19.515801), yaw/pitch (2.3°, −67.4°) through (7.5°, −75°), tick 6000, clear weather and the 1920×1080 preset at FOV 45. Match Ultra, SPBR-21, built-in PBR, sRGB and EV −1.06. If rebuilding the fixture, retain the reported canopy geometry and keep the replay save separate from the player's world.

The reference pair uses `dfc4bb3d` and `1c485d48` on Iris 1.10.6-vibris.3. A longer pair on the reported Iris build covers the slow turn with auto exposure. An unavailable preset or incomplete sequence leaves the visual check pending.

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"repro.json"} -->
<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"before-after.mp4"} -->

### Cause and verification

In the Dump Forest report the sun lay on the tangent plane of the affected leaf face. Rotating the camera changed the sign of the rounded view-space geometric cosine from +1.42e-9 to -1.04e-9 and back. The binary SSS-material reflection gate switched the full direct specular and diffuse terms. Across 2,726 shared world-space samples, the specular luminance at the three witness frames was 7.647, 0 and 7.597. The independently computed transmission stayed near 2.26–2.29 and the shadow input stayed near 0.49. The jump was already present in scene-linear direct lighting.

`1c485d48` replaces the binary test with a one-sided smoothstep in the geometric cosine. It suppresses roundoff within 1e-6 and reaches the original reflection weight at 1e-4. In the same witness frames the tangent specular term stayed at zero and the transmitted light tracked the original. The focused readback used Iris 1.10.6-vibris.2, Ultra, built-in PBR and SPBR-21. The running default Vibris instance replayed the fixed-position turn in a separate QA world with 60 identical poses per revision and -1.06 EV, then tested the same surface with the sun away from its tangent plane. The existing game restored the prior scene, settings and source after each job.

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"report.md"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"fixed-leaves.json"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"lighting-terms.png"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"before-after-vibris.mp4"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"front-vibris.png"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"live-audit.json"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"leaf-runtime-evidence.zip"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"AP20-leaf-grazing-fix.zip"} -->

<!-- vela:evidence {"run":"4605290f-70c4-4d6c-82fb-8c3bd133cfc8","path":"storage.json"} -->
### Random dark specks on the first-person hand in 2.0

The Dump Forest comparison used the ordinary 2.0 ZIPs from `c6f0261dc` and `ae0b2f02`, Minecraft 1.21.11, Iris 1.10.6-vibris.3, SPBR-21, built-in PBR, 1920 × 1080 and fixed −1.06 EV. Vibris used HUD-only capture with an empty right hand. The two runs matched all 16 camera poses, including eight stationary frames and a small turn.

The artefact starts in the solid G-buffer. Transparent hand fragments with alpha 0 and Iris cutoff 0.10 were accepted at pixels with seed 0 and texture LOD between −5.62 and −4.73. The negative exponent in the alpha-dither power produced a nonfinite result, then the zero dither weight contaminated the cutoff. Clamp the LOD to zero before the power. Minification still uses the original positive LOD, and magnification uses the original Iris cutoff.

On the common 29,607-pixel hand interior, the ordinary ZIP's black base-color readings fell from 118 to zero. Stationary display specks fell from 121–131 per frame to zero. Median sRGB luma on the remaining common hand surface moved from 0.34250 to 0.34502. The packaged lighting, GI and temporal compute programs are byte-identical. This comparison exercised empty-hand lighting and geometry.

<!-- vela:evidence {"run":"1c940b07-838d-4106-b5fc-6a0f20e498a0","path":"alpha-lod-verification.json"} -->
<!-- vela:evidence {"run":"1c940b07-838d-4106-b5fc-6a0f20e498a0","path":"ordinary-verification.json"} -->
<!-- vela:evidence {"run":"1c940b07-838d-4106-b5fc-6a0f20e498a0","path":"hand-before-after.png"} -->

### First-person emissive brightness after a hotbar change in 2.0

The ordinary 2.0 build from `2d055eae9` lost the compile-time pass and sample-base defines on the way into the ZIP. The four paired spatial passes consequently took the first-pass branch. Hand pixels skipped spatial reuse and could leave pairwise MIS metadata from the previous occupant for spatial shading to read. The generated `composite25`–`composite28` entries now retain indices 0–3 and sample bases 0, 7, 14 and 21. The first pass clears the hand's transient metadata at the generated atlas location before the subgroup early exit. The setting still controls which passes dispatch.

The 1920 × 1080 Dump Forest test used Iris 1.10.6-vibris.3 on Minecraft 1.21.11, SPBR-21, built-in PBR, fixed EV −2 and seven spatial samples. The player switched from dirt to a sea lantern and a torch with the real hotbar. Over the first 28 frames in which the emissive material entered the sampled region, the peak frame median of scene-linear green dropped from 396.73 to 118.39 for the sea lantern and from 375.03 to 14.99 for the torch. Frame zero denotes the first emitting sample in the fixed probe grid. A matched diagnostic patch recorded the same scene-linear composite stage in each ZIP.

The ordinary ZIP from `3c21cf98b` also passed the hold and same-item reload checks. Sea lantern and torch hand medians differed by 0.11% and 1.64%, and the sampled wall by 0.59% and 1.02%. Every sampled hand pixel had cleared metadata. The stock ordinary sea lantern capture retained nonzero metadata at 2,029 of 14,300 hand pixels after the switch. The four packaged spatial pass variants compiled separately, and a fixed-input replay isolated the effect of clearing the metadata. The [GI topic](global-illumination.md) describes how the spatial passes feed shading.

<!-- vela:evidence {"run":"4147b632-bd5a-46ca-937c-c03c0f7cdbf9","path":"report.md"} -->
<!-- vela:evidence {"run":"4147b632-bd5a-46ca-937c-c03c0f7cdbf9","path":"summary.json"} -->
<!-- vela:evidence {"run":"4147b632-bd5a-46ca-937c-c03c0f7cdbf9","path":"switch-traces.png"} -->
<!-- vela:evidence {"run":"4147b632-bd5a-46ca-937c-c03c0f7cdbf9","path":"steady-readbacks.png"} -->
<!-- vela:evidence {"run":"4147b632-bd5a-46ca-937c-c03c0f7cdbf9","path":"hotbar-readbacks.zip"} -->


## First-person hand lighting in 2.2

Hand and primary GI rays share the hybrid hit resolver, including probe-to-sky distance fading on a clear miss. The camera receiver uses eye skylight for the Minecraft attenuation option. A world receiver also has its own lightmap sample. Trace exhaustion contributes zero. Hand shading evaluates the low-frequency incident field with the GI diffuse response and the RGB split-sum specular LUT. The rough end of the specular lobe uses the cosine-filtered field about the resolved normal. Glass transmission retains its interface Fresnel.

In CraftCollection2 at 1080p, 4,096 rays and 0.95 history, 11 opaque held-item taps were compared in three runs after 320 warm-up frames per arm. Each tap was averaged over 128 frames before computing its relative change. The median change was −3.5% for the shared environment path versus the preceding shader and −5.1% for the receiver changes versus the environment-only version. Together they gave −8.4% versus the preceding shader on this view.

<!-- vela:evidence {"run":"ab87f044-a4d6-4b1f-a5ab-1e536ae7f984","path":"cave.json"} -->

<!-- vela:evidence {"run":"ab87f044-a4d6-4b1f-a5ab-1e536ae7f984","path":"AP-2.2-hand-gi.zip"} -->

The hand lighting slider now covers 1,024 to 65,536 rays in 13 steps and defaults to 4,096. Setup writes the selected count divided by 64 to the indirect dispatch command at byte 16,368 of buffer 0. Each trace group writes 400 bytes of partial sums into the area beginning at byte 16,384. HDR gamut setup finishes using that area before the hand trace runs. At 65,536 rays the last group ends at byte 425,984. The offline check compiles all three generated stages at every setting with and without debug exposure. An offscreen OpenGL test with constant incident radiance also reads back every group's partials, the updated SH coefficients, and the guard bytes beyond the scratch area. The cave measurements below used the earlier slider.

<!-- vela:evidence {"run":"662ea219-206b-49ec-95a7-ce9f2c336294","path":"result.json"} -->

<!-- vela:evidence {"run":"662ea219-206b-49ec-95a7-ce9f2c336294","path":"Alpha Piscium 2.2 Hand 64k.zip"} -->

Revision `f6c08900699ab9f7c23973098fbb14d5fd7df2cc` traces the incident field at the camera. The two hands and held items share nine RGB SH coefficients in world space. Terrain → ReSTIR SSGI → Hand lighting rays selects 64, 256, 512 or 1024 directions per frame. The default is 1024. After tracing the world in 64-lane groups, a later dispatch combines the partial sums and updates the coefficients with the selected 0.8 or 0.9 history weight. An 8×8 equal-solid-angle intensity histogram guides the next frame's sampling. A quarter of the probability remains uniform, and every ray is weighted by its sampling density. The histogram stores sampling preferences while the current frame supplies the light.

In the CraftCollection2 cave at native 1080p on Iris 1.10.6-vibris.3, eleven continuously covered taps on the first-person item measured a median 95th-percentile adjacent-frame output luma change of 59.3% of their mean on the original uniform 64-ray sequence. The guided values across the menu were 33.7%, 18.4%, 14.3% and 8.6%, measured over 128 warmed frames per setting. The fixed 1024-direction control missed bright directions and reduced mean linear item luminance by 78%. See the run for the renderer, exposure, second camera, raw coefficients, visible taps, motion response and reverse-order GPU measurements. The capture package is `e8b9161201e6b07814ff343fc56bc6bfd366ef8d`, SHA-256 `56c3b5c8900c42f8632c92bfae7a3bab40c731a1e4abc5c6f9a498f5920e2b8a`.

The hand has separate solid/translucent material, depth and glint. World water, Hi-Z and screen-space reflection/refraction keep their world depths behind a raised shield. DOF focus and preparation use the visible hand depth, and the ordinary and screenshot paths consume the composited hand. A real shield raise moved the central focus target from 13.88 to 0.861, with four covered water samples retaining the riverbed Hi-Z within 0.000002. Digit-key dirt → sea lantern and subsequent Iris reload agreed within 3.07% at three covered linear-light taps. The Dump Forest dark-point regression found zero dark points at 16 matched poses. Emission from the held item into the world is tracked under 2.3.

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"RAYS.md"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"REPORT.md"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"Alpha Piscium 2.2 Hand Lighting Rays.zip"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"rays-results.json"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"rays-motion.json"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"rays-packed-audit.json"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"CraftCollection-hand-flicker.png"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"manual-summary.json"} -->

<!-- vela:evidence {"run":"1d302bc3-83a0-47d6-869b-05c141960493","path":"hand-receiver-validation.zip"} -->
