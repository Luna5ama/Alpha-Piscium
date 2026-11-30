#ifndef SKIP_UNIFORMS
uniform vec2 uval_rtwsmMin;

uniform vec3 uval_sunDirView;
uniform vec3 uval_sunDirWorld;

uniform vec3 uval_moonDirView;
uniform vec3 uval_moonDirWorld;

uniform vec3 uval_shadowLightDirView;
uniform vec3 uval_shadowLightDirWorld;

uniform vec3 uval_upDirView;

uniform bool uval_sunVisible;
uniform vec2 uval_sunNdcPos;
uniform bool uval_moonVisible;
uniform vec2 uval_moonNdcPos;

uniform float uval_dayNightTransition;

uniform vec3 uval_cuDetailWind;

uniform vec2 uval_mainImageSize;
uniform vec2 uval_mainImageSizeRcp;
uniform int uval_mainImageSizeIX;
uniform int uval_mainImageSizeIY;
uniform vec2 uval_renderImageSize;
uniform vec2 uval_renderImageSizeRcp;

uniform vec3 uval_cameraDelta;
uniform float uval_cameraSpeed;

uniform vec2 uval_taaJitter;
uniform vec2 uval_prevTaaJitter;
uniform vec2 uval_taaJitterUV;
uniform vec2 uval_prevTaaJitterUV;
uniform vec2 uval_r2Frame;
uniform int uval_restirSpatialTileOffsetX;
uniform int uval_restirSpatialTileOffsetY;
ivec2 uval_restirSpatialTileOffset = ivec2(uval_restirSpatialTileOffsetX, uval_restirSpatialTileOffsetY);
#endif

ivec2 uval_mainImageSizeI = ivec2(uval_mainImageSizeIX, uval_mainImageSizeIY);

#ifndef SKIP_UNIFORMS
ivec2 uval_renderImageSizeI = ivec2(uval_renderImageSize);
vec2 uval_renderToOutputUV = uval_renderImageSize * uval_mainImageSizeRcp;

// A render-sized signal occupies the leading valid rectangle of a
// full output tile. Clamp the filter footprint before remapping UV.
vec2 render_atlasSampleUV(vec2 uv) {
    return clamp(uv * uval_renderImageSize, vec2(0.5), uval_renderImageSize - 0.5) * uval_mainImageSizeRcp;
}

vec2 render_atlasGatherUV(vec2 uv) {
    return clamp(uv * uval_renderImageSize, vec2(1.0), max(vec2(1.0), uval_renderImageSize - 1.0)) * uval_mainImageSizeRcp;
}

vec2 render_atlasGatherTexel(vec2 texel) {
    return clamp(texel, vec2(1.0), max(vec2(1.0), uval_renderImageSize - 1.0));
}

ivec2 render_fromOutputPixel(ivec2 pixel) {
    return clamp(ivec2((vec2(pixel) + 0.5) * uval_renderToOutputUV), ivec2(0), uval_renderImageSizeI - 1);
}
#endif

#if defined(SETTING_TAA) && SETTING_TEMPORAL_RENDER_SCALE == 50
#define AP_RENDER_DISPATCH_SCALE 0.5
#elif defined(SETTING_TAA) && SETTING_TEMPORAL_RENDER_SCALE == 67
#define AP_RENDER_DISPATCH_SCALE 0.666667
#else
#define AP_RENDER_DISPATCH_SCALE 1.0
#endif
