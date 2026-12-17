# Shadows

Alpha Piscium's shadow path consists of shadow rasterization, RTWSM warping, screen-space shadow sampling, and
direct-light consumption. RTWSM analyzes importance near the end of a frame to prepare an adaptive mapping for later
shadow rasterization.

## Code map

| Path | Responsibility |
| --- | --- |
| [`shaders/pass/geometry/ShadowPass.*.glsl`](../../shaders/pass/geometry/) | Shadow vertex, geometry, and fragment entry points |
| Root `shadow*`, `dh_shadow*` wrappers | World, block, cutout, entity, water, and DH variants |
| [`shaders/pass/shadowcomp/EvaluateShadowWaterNormal.glsl`](../../shaders/pass/shadowcomp/EvaluateShadowWaterNormal.glsl) | Evaluates water normals after shadow geometry |
| [`RTWSM.glsl`](../../shaders/techniques/rtwsm/RTWSM.glsl), [`Backward.glsl`](../../shaders/techniques/rtwsm/Backward.glsl) | Warped shadow coordinates and backward mapping |
| [`IMapCollapse.comp.glsl`](../../shaders/techniques/rtwsm/IMapCollapse.comp.glsl), [`IMapBlur.comp.glsl`](../../shaders/techniques/rtwsm/IMapBlur.comp.glsl) | Screen-importance collapse and blur |
| [`GetWarp.comp.glsl`](../../shaders/techniques/rtwsm/GetWarp.comp.glsl), [`Write2DWarp.comp.glsl`](../../shaders/techniques/rtwsm/Write2DWarp.comp.glsl) | Builds and writes the next warp |
| [`ShadowSampleSetup`](../../shaders/pass/composite/ShadowSampleSetup.comp.glsl), [`ShadowSampleSSS`](../../shaders/pass/composite/ShadowSampleSSS.comp.glsl), [`ShadowSample`](../../shaders/pass/composite/ShadowSample.comp.glsl) | Screen-space shadow-sample queue and output |

## Per-frame flow

| Order | Pass / stage | Description |
| --- | --- | --- |
| 1 | [`ClearRTWSM`](../../shaders/pass/begin/ClearRTWSM.comp.glsl) | Clears per-frame RTWSM accumulation/queue state |
| 2 | Shadow wrappers; [`ShadowPass.vert.glsl`](../../shaders/pass/geometry/ShadowPass.vert.glsl) | Rasterizes through the current RTWSM warp; performs forward analysis during shadow rasterization |
| 3 | [`EvaluateShadowWaterNormal`](../../shaders/pass/shadowcomp/EvaluateShadowWaterNormal.glsl) | Evaluates shadow-water normals |
| 4 | [`ShadowSampleSetup`](../../shaders/pass/composite/ShadowSampleSetup.comp.glsl) | Creates the sampling work |
| 5 | [`ShadowSampleSSS`](../../shaders/pass/composite/ShadowSampleSSS.comp.glsl) | Processes SSS samples through indirect dispatch from SSBO 0 offset 32 |
| 6 | [`ShadowSample`](../../shaders/pass/composite/ShadowSample.comp.glsl); [`DirectLighting`](../../shaders/pass/composite/DirectLighting.glsl) | Performs main shadow filtering and accompanying backward analysis; DirectLighting consumes the result |
| 7 | [`IMapCollapse`](../../shaders/techniques/rtwsm/IMapCollapse.comp.glsl), [`IMapBlur`](../../shaders/techniques/rtwsm/IMapBlur.comp.glsl), [`GetWarp`](../../shaders/techniques/rtwsm/GetWarp.comp.glsl), [`Write2DWarp`](../../shaders/techniques/rtwsm/Write2DWarp.comp.glsl) | After translucency/volumetrics, collapses and blurs current screen importance, computes a warp, and writes the 2D warp back |

## Resources

Fixed RTWSM tiles in [`shaders/shadesmith.json`](../../shaders/shadesmith.json):

- `persistent_rtwsm_importance2D`: 256×256 R32F.
- `persistent_rtwsm_importance1D`, `persistent_rtwsm_importance1DBlurred`: 256×2 R32F.
- `persistent_rtwsm_warp`, `persistent_rtwsm_texelSize`: 256×2 R32F.
- `persistent_rtwsm_warpTexelSize`: 256×256 RGBA16.

The fixed tiles persist importance, warp, and texel-size data across the raster/composite boundary. [
`scripts/shaders.properties`](../../scripts/shaders.properties) also owns shadow blending; do not move blend behavior
into shader heuristics.

## Settings

- Base: `SETTING_SHADOW_MAP_RESOLUTION`, `shadowDistance`.
- RTWSM forward/backward: `SETTING_RTWSM_F*`, `SETTING_RTWSM_B*`.
- PCSS: blocker-search count, sample count, blocker/visibility penumbra factors.
- SSS: sample count and depth/diffuse ranges in the material screen.

Profiles scale shadow resolution, distance, blocker search, and sample count. Settings are declared in [
`scripts/options.main.kts`](../../scripts/options.main.kts); project properties derive RTWSM minimum values as custom
uniforms.

On `2.0/dev`, default shadow sampling uses level zero of both shadow-depth textures.
With `SETTING_DEBUG_RTWSM` enabled, [the pack configuration](../../shaders/base/Configs.glsl) requests their mip chains
through `generateShadowMipmap`. The [final entry](../../shaders/pass/composite/Final.frag.glsl) includes the options
before that configuration. On Iris 1.10.6-vibris.3, a reload of the 720p shadow-forest preset exposed one level per
texture by default and eleven per texture with RTWSM debug enabled. The [original measurement](../experiments/2026-11-28-whole-renderer.md)
also records the timing for the default path on two other scenes.

## Near detail and warp stability

On 2026-12-10 the maintainer reported that including distant terrain in the view degraded nearby shadows, that some
regions with little visible shadow contribution received substantial detail, and that shadow edges moved on warp
updates. The following observations apply to the source at `9428a05b78a3`. The contribution of each effect to the
reported scene still needs a frame sequence.

- Forward importance uses the current shadow projection. Backward importance writes into the same grid using the next
  projection, before the surface shadow pass can return early for fully occluded, non-subsurface receivers. When the
  fitted bounds change, equal bin indices can refer to different places. [Forward](../../shaders/pass/geometry/ShadowPass.vert.glsl),
  [backward](../../shaders/techniques/rtwsm/Backward.glsl), [consumer](../../shaders/pass/composite/ShadowSample.comp.glsl)
- Each axis takes a maximum along the other axis. Two diagonal peaks can increase density at both empty cross positions.
  The reduction reads even indices along its scan direction. An isolated peak at `(41, 83)` enters neither axis, while
  one at `(42, 84)` enters both. [Axis reduction](../../shaders/techniques/rtwsm/IMapCollapse.comp.glsl)
- The history filter admits increases immediately and quantizes importance in quarter-octave steps. The final warp
  normalizes each axis by its total. The prefix pass also indexes a 16-float shared array with local indices up to 255.
  [Importance filter](../../shaders/techniques/rtwsm/IMapBlur.comp.glsl), [warp construction](../../shaders/techniques/rtwsm/GetWarp.comp.glsl)

For a visual comparison, fix the sun and player position and turn until a distant hillside enters the frame beside a
nearby fence shadow. Track the same fence edge in world space before TAA. Hold the fitted projection and the warp fixed
in separate runs to distinguish their effects. A low sun with an off-screen caster also checks that a nearby receiver
keeps its shadow when importance comes from visible surfaces.

## Distant Horizons

[`scripts/shaders.properties`](../../scripts/shaders.properties) currently sets `dhShadow.enabled=false` because the
Fabric DH shadow path is still marked broken. `dh_shadow.*` entry wrappers exist for integration code, but runtime DH
shadows must not be assumed enabled in documentation or tests.

## Maintenance invariants

- RTWSM is cross-frame feedback; validate current shadow stability and next-frame warp response.
- Keep importance, warp, and shadow-coordinate resolution/orientation consistent.
- Change setup, indirect layout, SSS, and main-sample consumers together.
- Test sun/moon transitions, fast turns, near/far motion, water, thin cutouts, SSS, and shadow distances.
