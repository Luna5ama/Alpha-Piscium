#include "/util/Coords.glsl"
#include "/util/GBufferData.glsl"
#include "/util/AgxInvertible.glsl"
#include "/techniques/temporal/CoveredRadiance.glsl"

layout(local_size_x = 8, local_size_y = 8) in;

#if defined(SETTING_TAA) && SETTING_DEBUG_OUTPUT == 0
#if SETTING_TEMPORAL_RENDER_SCALE < 100
const vec2 workGroupsRender = vec2(1.0, 1.0);
#else
const ivec3 workGroups = ivec3(1, 1, 1);
#endif
layout(r32ui) uniform writeonly uimage2D uimg_r32ui;

float temporal_radianceKernel(vec2 offset) {
    float radius2 = min(dot(offset, offset), 4.0);
    float a = 0.4 * radius2 - 1.0;
    float b = 0.25 * radius2 - 1.0;
    return (1.5625 * a * a - 0.5625) * b * b;
}

vec4 temporal_historyWeights(float t) {
    vec4 distance = vec4(1.0 + t, t, 1.0 - t, 2.0 - t);
    vec4 angle = max(3.14159265 * distance, vec4(1e-6));
    vec4 weights = sin(angle) * sin(0.5 * angle) / (0.5 * angle * angle);
    return weights / dot(weights, vec4(1.0));
}

vec3 temporal_sampleRadianceHistory(ivec2 base, vec2 phase) {
    vec4 wx = temporal_historyWeights(phase.x);
    vec4 wy = temporal_historyWeights(phase.y);
    vec3 rgb = vec3(0.0), low = vec3(65504.0), high = vec3(0.0);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            vec3 tap = temporal_previousRadiance(base + ivec2(x - 1, y - 1));
            rgb += wx[x] * wy[y] * tap;
            if (x >= 1 && x <= 2 && y >= 1 && y <= 2) {
                low = min(low, tap);
                high = max(high, tap);
            }
        }
    }
    return clamp(rgb, low, high);
}

void main() {
    if (SETTING_TEMPORAL_RENDER_SCALE >= 100) return;
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pixel, uval_mainImageSizeI))) return;
    vec2 uv = (vec2(pixel) + 0.5) * uval_mainImageSizeRcp;
    vec2 query = uv * uval_renderImageSize + uval_taaJitter - 0.5;
    ivec2 center = ivec2(floor(query + 0.5));
    ivec2 inputCenter = ivec2(uv * uval_renderImageSize);
    float kernelScale = min(1.99, uval_mainImageSize.x / uval_renderImageSize.x);
    vec4 observation = vec4(0.0);
    vec3 low = vec3(65504.0), high = vec3(0.0);
    float depth = -65536.0;
    int leaves = 0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 offset = ivec2(x, y);
            ivec2 tap = clamp(center + offset, ivec2(0), uval_renderImageSizeI - 1);
            vec3 color = texelFetch(usam_main, tap, 0).rgb;
            color = any(isnan(color)) || any(isinf(color)) ? vec3(0.0) : clamp(color, 0.0, 65504.0);
            float weight = temporal_radianceKernel((vec2(tap) - query) * kernelScale);
            observation += vec4(color, 1.0) * weight;
            low = min(low, color);
            high = max(high, color);
            uint material = texelFetch(usam_gbufferSolidData2, tap, 0).r;
            leaves += int(bitfieldExtract(material, GBUFFER_TERRAIN_CUTOUT_BIT, 1) != 0u &&
                texelFetch(usam_gbufferSolidViewZ, tap, 0).r > -65535.0);
            depth = max(depth, texelFetch(usam_gbufferSolidViewZ, clamp(inputCenter + offset, ivec2(0), uval_renderImageSizeI - 1), 0).r);
        }
    }

    float mass = max(observation.a, 0.0);
    vec3 centerColor = texelFetch(usam_main, clamp(center, ivec2(0), uval_renderImageSizeI - 1), 0).rgb;
    vec3 color = mass > 1e-4 ? clamp(observation.rgb / mass, low, high) : clamp(centerColor, low, high);
    vec3 view = coords_toViewCoord(uv, depth <= -65535.0 ? -1.0 : depth, global_camProjInverse);
    vec4 previous = depth <= -65535.0 ? vec4(mat3(gbufferPrevModelView) * (mat3(gbufferModelViewInverse) * view), 0.0)
        : coord_viewCurrToPrev(vec4(view, 1.0), false);
    vec4 clip = global_prevCamProj * previous;
    vec2 pos = (clip.xy / max(clip.w, 1e-7) * 0.5 + 0.5) * uval_mainImageSize - 0.5;
    ivec2 base = ivec2(floor(clamp(pos, vec2(-2.0), uval_mainImageSize + 2.0)));
    bool moving = length(pos - vec2(pixel)) > 0.04;
    if (leaves > 0 && frameCounter > 1 && global_taaResetFactor.z > 0.0 && clip.w > 0.0 &&
        all(greaterThanEqual(base, ivec2(1))) && all(lessThan(base + 2, uval_mainImageSizeI))) {
        vec3 old = temporal_sampleRadianceHistory(base, fract(pos));
        old = mix(old, clamp(old, low, high), 0.75);
        float priorMass = min(float(frameCounter - 1), moving ? 3.24 : 21.6);
        color = agxInvertible_inverse(mix(agxInvertible_forward(old), agxInvertible_forward(color), mass / (priorMass + mass)));
    }
    if (any(isnan(color)) || any(isinf(color))) color = vec3(0.0);
    uint encoded = temporal_packRadiance(color, moving && leaves >= 8);
    if ((frameCounter & 1) == 0) history_temporalRadianceEven_store(pixel, uvec4(encoded));
    else history_temporalRadianceOdd_store(pixel, uvec4(encoded));
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
void main() {}
#endif
