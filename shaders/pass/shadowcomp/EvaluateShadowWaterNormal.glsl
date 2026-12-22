#define GLOBAL_DATA_MODIFIER buffer

#include "/util/BitPacking.glsl"
#include "/util/Coords.glsl"
#include "/util/Rand.glsl"
#include "/techniques/WaterWave.glsl"

// Each invocation owns a 2x2 quad, so a work group covers one 16x16 tile.
layout(local_size_x = 8, local_size_y = 8) in;
const ivec3 workGroups = ivec3(SHADOW_MAP_SIZE_D16, SHADOW_MAP_SIZE_D16, 1);

layout(rgb10_a2) uniform image2D uimg_shadow_waterNormal;

#ifdef SETTING_WATER_CAUSTICS
shared uint shared_tileHasWater;

// Lets the caustics passes skip dry tiles, or everything when the shadow map holds no water.
void listWaterTile(vec4 waterMask) {
    if (gl_LocalInvocationIndex == 0u) {
        shared_tileHasWater = 0u;
    }
    barrier();
    if (any(greaterThan(waterMask, vec4(0.0)))) {
        shared_tileHasWater = 1u;
    }
    barrier();
    if (gl_LocalInvocationIndex == 0u && shared_tileHasWater != 0u) {
        global_dispatchSize7.x = uint(uval_mainImageSizeI.x + 15) / 16u;
        uint index = atomicAdd(global_dispatchSize6.w, 1u);
        atomicMax(global_dispatchSize6.x, min(index + 1u, 1024u));
        atomicMax(global_dispatchSize6.y, index / 1024u + 1u);
        indirectComputeData[WATER_TILE_LIST_BASE + index] = packUInt2x16(gl_WorkGroupID.xy);
    }
}
#endif

void main() {
    ivec2 quadPos = ivec2(gl_GlobalInvocationID.xy) * 2;
    vec4 waterMask4 = textureGather(usam_shadow_waterMask, vec2(quadPos + 1) * SHADOW_MAP_SIZE.y, 0);
    #ifdef SETTING_WATER_CAUSTICS
    listWaterTile(waterMask4);
    #endif

    // textureGather returns the quad counterclockwise from its upper left texel.
    const ivec2 QUAD_OFFSETS[4] = ivec2[](ivec2(0, 1), ivec2(1, 1), ivec2(1, 0), ivec2(0, 0));
    for (int i = 0; i < 4; ++i) {
        ivec2 texelPos = quadPos + QUAD_OFFSETS[i];
        // Iris bug, must have some reference to the sampler for shadow image to work
        if (waterMask4[i] > 0.5 && all(lessThan(texelPos, textureSize(usam_shadow_waterNormal, 0)))) {
            vec2 screenPos = texelFetch(usam_shadow_unwarpedUV, texelPos, 0).rg;

            float shadowDepth = texelFetch(shadowtex0, texelPos, 0).r;
            vec3 shadowScreenPos = vec3(screenPos, shadowDepth);

            vec3 shadowNDCPos = shadowScreenPos * 2.0 - 1.0;
            vec4 shadowViewPos = global_shadowProjInverse * vec4(shadowNDCPos, 1.0);
            shadowViewPos /= shadowViewPos.w;
            vec4 scenePos = global_shadowViewInverse * global_shadowRotationMatrixInverse * shadowViewPos;

            vec3 waveWorldPos = (scenePos.xyz + cameraPosition) * WAVE_POS_BASE;

            const float NORMAL_EPS = 0.1;
            const float NORMAL_WEIGHT = SETTING_WATER_NORMAL_SCALE;
            float waveHeightC = waveHeight(waveWorldPos, true);
            float waveHeightX = waveHeight(waveWorldPos + vec3(NORMAL_EPS * WAVE_POS_BASE, 0.0, 0.0), true);
            float waveHeightZ = waveHeight(waveWorldPos + vec3(0.0, 0.0, NORMAL_EPS * WAVE_POS_BASE), true);
            vec3 waveNormal = vec3(
                waveHeightX,
                NORMAL_EPS,
                waveHeightZ
            );
            waveNormal.xz -= waveHeightC;
            waveNormal.xz *= NORMAL_WEIGHT;
            vec3 waterNormal = normalize(waveNormal);

            imageStore(uimg_shadow_waterNormal, texelPos, vec4(waterNormal * 0.5 + 0.5, 1.0));
        }
    }
}