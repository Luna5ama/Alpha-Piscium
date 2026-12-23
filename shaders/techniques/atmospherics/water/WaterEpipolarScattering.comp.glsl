/*
    References:
        [EPI20] Epic Games, Inc. "Unreal Engine Sky Atmosphere Rendering Technique". 2020.
            MIT License. Copyright (c) 2020 Epic Games, Inc.
            https://github.com/sebh/UnrealEngineSkyAtmosphere
        [INT17] Intel Corporation. "Outdoor Light Scattering Sample". 2017.
            Apache License 2.0. Copyright (c) 2017 Intel Corporation.
            https://github.com/GameTechDev/OutdoorLightScattering
        [WDT22] Wo De Tian (oh my god). "一个简单的体积云多重散射近似方法" (A Simple Multiple Scattering Approximation for Volumetric Clouds). 2022.
            https://zhuanlan.zhihu.com/p/457997155

        You can find full license texts in /licenses
*/
#include "Constants.glsl"
#include "../air/RaymarchingBase.glsl"
#include "../air/lut/API.glsl"
#include "../Utils.glsl"
#include "/techniques/rtwsm/RTWSM.glsl"
#include "/util/Coords.glsl"
#include "/util/Lighting.glsl"
#include "/util/Rand.glsl"
#include "/util/Celestial.glsl"

#if SETTING_SLICE_SAMPLES == 128
#define WORK_GROUP_SIZE 128
#define LOOP_COUNT 1
#elif SETTING_SLICE_SAMPLES == 256
#define WORK_GROUP_SIZE 256
#define LOOP_COUNT 1
#elif SETTING_SLICE_SAMPLES == 512
#define WORK_GROUP_SIZE 256
#define LOOP_COUNT 2
#elif SETTING_SLICE_SAMPLES == 1024
#define WORK_GROUP_SIZE 256
#define LOOP_COUNT 4
#endif
layout(local_size_x = 1, local_size_y = WORK_GROUP_SIZE) in;
const ivec3 workGroups = ivec3(SETTING_EPIPOLAR_SLICES, 1, 1);

layout(rgba32ui) uniform restrict uimage2D uimg_frgba32ui;

vec2 _processShadowSampleUV(vec2 sampleShadowUV, ivec2 randCoord) {
    float rv = rand_stbnVec1(randCoord, frameCounter);
    vec2 dir = rand_stbnUnitVec211(randCoord, frameCounter);
    float sqrtJitterR = sqrt(rv);
    float r = ldexp(sqrtJitterR, -12 + SETTING_LIGHT_SHAFT_SOFTNESS);
    vec2 result = sampleShadowUV;
    result += r * dir * vec2(global_shadowProj[0][0], global_shadowProj[1][1]);
    result = rtwsm_warpTexCoord(result);
    return result;
}
// Largest table position any sample of the slice reads, plus one. Zero when none crosses water.
shared uint shared_sliceShadowReach;
shared vec4 shared_sliceShadowScreenStartEnd;
shared vec3 shared_sliceShadowScreenStartLength;
#define SHADOW_SAMPLE_COUNT (WORK_GROUP_SIZE * SETTING_WATER_SHADOW_SAMPLE_POOL_SIZE)
shared vec2 shared_sliceShadowSamples[SHADOW_SAMPLE_COUNT];


void loadSharedShadowSample(uint index) {
    ivec2 randCoord = ivec2(gl_WorkGroupID.x, index);
    float fi = float(index) + rand_stbnVec1(randCoord, frameCounter) - 0.5;
    float t = saturate(pow2(saturate(fi / float(SHADOW_SAMPLE_COUNT - 1))));

    vec4 endPoints = shared_sliceShadowScreenStartEnd;
    vec2 sampleShadowUV = mix(endPoints.xy, endPoints.zw, t);
    sampleShadowUV.xy = _processShadowSampleUV(sampleShadowUV.xy, randCoord);

    float shadowSampleDepth = texture(shadowtex1, sampleShadowUV).r;
    vec2 ndcCoord = sampleShadowUV * 2.0 - 1.0;
    float edgeCoord = max(abs(ndcCoord.x), abs(ndcCoord.y));
    float edgeBlend = linearStep(1.0 - SHADOW_MAP_SIZE.y * 16, 1.0, edgeCoord);
    shadowSampleDepth = mix(shadowSampleDepth, 1.0, edgeBlend);

    vec2 sampleData = vec2(1.0);
    sampleData.x = shadowSampleDepth;

    #ifdef SETTING_WATER_SCATTERING_REFRACTION_APPROX
    float waterMask = texture(usam_shadow_waterMask, sampleShadowUV.xy).r;
    if (waterMask > 0.0) {
        const float STRENGTH_POWER = ldexp(1.0, SETTING_WATER_SCATTERING_REFRACTION_APPROX_CONTRAST);
        vec3 waterNormal = texture(usam_shadow_waterNormal, sampleShadowUV.xy).xyz * 2.0 - 1.0;
        waterNormal = normalize(waterNormal);
        float refractBoost = pow(saturate(pow2(dot(waterNormal, vec3(0.0, 1.0, 0.0)))), STRENGTH_POWER);
        sampleData.y = mix(refractBoost, 1.0, edgeBlend);
        if (shadowSampleDepth >= 1.0) {
            sampleData.y = 1.0;
        }
    }
    #endif

    shared_sliceShadowSamples[index] = sampleData;
}

void screenViewRaymarch_init(vec2 screenPos) {
    if (gl_LocalInvocationIndex == 0) {
        vec3 viewDir = normalize(coords_toViewCoord(screenPos, -1.0, global_camProjInverse));
        vec3 sliceNormal = normalize(cross(uval_shadowLightDirView, viewDir));
        vec3 perpViewDir = normalize(cross(uval_shadowLightDirView, sliceNormal));
        perpViewDir = faceforward(-perpViewDir, viewDir, perpViewDir);

        vec3 sliceShadowStartView = perpViewDir * near;
        vec3 sliceShadowEndView = perpViewDir * shadowDistance;

        vec4 sliceShadowStartScene = gbufferModelViewInverse * vec4(sliceShadowStartView, 1.0);
        vec4 sliceShadowEndScene = gbufferModelViewInverse * vec4(sliceShadowEndView, 1.0);

        vec4 sliceShadowStartShadowClip = global_shadowProj * global_shadowRotationMatrix * global_shadowView * sliceShadowStartScene;
        vec4 sliceShadowEndShadowClip = global_shadowProj * global_shadowRotationMatrix * global_shadowView * sliceShadowEndScene;

        vec2 sliceShadowStartShadowScreen = sliceShadowStartShadowClip.xy / sliceShadowStartShadowClip.w;
        sliceShadowStartShadowScreen = sliceShadowStartShadowScreen * 0.5 + 0.5;
        vec2 sliceShadowEndShadowScreen = sliceShadowEndShadowClip.xy / sliceShadowEndShadowClip.w;
        sliceShadowEndShadowScreen = sliceShadowEndShadowScreen * 0.5 + 0.5;

        shared_sliceShadowScreenStartEnd = vec4(sliceShadowStartShadowScreen, sliceShadowEndShadowScreen);
        shared_sliceShadowScreenStartLength = vec3(sliceShadowStartShadowScreen, distance(sliceShadowStartShadowScreen, sliceShadowEndShadowScreen));
    }

    if (gl_LocalInvocationIndex == 0) {
        shared_sliceShadowReach = 0u;
    }
    barrier();
}

float compT(vec3 startLength, vec3 shadowPos) {
    return saturate(distance(shadowPos.xy, startLength.xy) / startLength.z);
}

void screenViewRaymarch_reserve(vec3 startShadowPos, vec3 endShadowPos) {
    vec3 startLength = shared_sliceShadowScreenStartLength;
    float t = max(compT(startLength, startShadowPos), compT(startLength, endShadowPos));
    atomicMax(shared_sliceShadowReach, uint(sqrt(t) * float(SHADOW_SAMPLE_COUNT - 1)) + 1u);
}

void screenViewRaymarch_fill() {
    barrier();
    // Two spare entries absorb rounding in the interpolated lookup.
    uint count = shared_sliceShadowReach == 0u ? 0u : min(shared_sliceShadowReach + 2u, uint(SHADOW_SAMPLE_COUNT));
    for (uint index = gl_LocalInvocationIndex; index < count; index += WORK_GROUP_SIZE) {
        loadSharedShadowSample(index);
    }
    barrier();
}

vec2 atmosphere_sample_shadow(vec3 startShadowPos, vec3 endShadowPos, float jitter, float segmentLen, float lightRayLen1, float lightRayLen2) {
    vec3 startLength = shared_sliceShadowScreenStartLength;
    float startT = compT(startLength, startShadowPos);
    float endT = compT(startLength, endShadowPos);
    endShadowPos = startShadowPos + (endShadowPos - startShadowPos) / max(endT, 1.0);
    const uint SHADOW_STEPS = SETTING_WATER_SHADOW_SAMPLE;
    vec2 startTAndDepth = vec2(startT, startShadowPos.z);
    vec2 stepT = vec2(endT - startT, endShadowPos.z - startShadowPos.z);
    float rcpSteps = rcp(float(SHADOW_STEPS));
    vec2 shadowSum = vec2(0.0);

    float sigmaT = (mmax3(WATER_SCATTERING) + mmax3(WATER_EXTINCTION)) * 0.5;
    float S = segmentLen;
    float L1 = lightRayLen1;
    float L2 = lightRayLen2;
    float k = sigmaT * (1.0 + (L2 - L1) / S);
    float a = 1.0 - exp(-k * S);
    float kS = -rcp(k * S);

    for (uint i = 0u; i < SHADOW_STEPS; ++i) {
        float fi = float(i) + jitter;
        fi *= rcpSteps;
        fi = log(1.0 - fi * a) * kS;

        vec2 sampleTAndDepth = saturate(startTAndDepth + fi * stepT);
        float indexF = sqrt(sampleTAndDepth.x) * float(SHADOW_SAMPLE_COUNT - 1);

        uint index = uint(indexF);
        vec2 sampleData = shared_sliceShadowSamples[index];
        float shadowTerm = float(sampleData.x >= sampleTAndDepth.y);
        shadowSum.x += shadowTerm;
        shadowSum.y += sampleData.y;
    }
    shadowSum /= float(SHADOW_STEPS);
    return shadowSum;
}

const vec3 ORIGIN_VIEW = vec3(0.0);

float waterSurfaceDistance(vec3 shadowUVPos) {
    shadowUVPos.xy = rtwsm_warpTexCoord(shadowUVPos.xy);
    vec2 ndcCoord = shadowUVPos.xy * 2.0 - 1.0;
    float edgeCoord = max(abs(ndcCoord.x), abs(ndcCoord.y));
    if (edgeCoord > 1.0 - SHADOW_MAP_SIZE.y * 16) {
        return -1.0;
    }
    if (texture(usam_shadow_waterMask, shadowUVPos.xy).r < 0.9) {
        return -1.0;
    }
    float sampleDepth = texture(shadowtex0, shadowUVPos.xy).r;
    if (texture(shadowtex1, shadowUVPos.xy).r <= sampleDepth) {
        return -1.0;
    }
    return abs(rtwsm_linearDepth(shadowUVPos.z) - rtwsm_linearDepth(sampleDepth));
}

ScatteringResult raymarchWaterVolume(
    vec3 rayStart,
    vec3 rayEnd,
    vec3 shadowStart,
    vec3 shadowEnd,
    float jitter
) {
    ScatteringResult result = scatteringResult_init();
    AtmosphereParameters atmosphere = getAtmosphereParameters();

    float startLightRayLength = waterSurfaceDistance(shadowStart);
    float endLightRayLength = waterSurfaceDistance(shadowEnd);
    float rcpShadowY = rcp(max(abs(uval_shadowLightDirWorld.y), 1e-10));
    float startWorldHeight = rayStart.y + cameraPosition.y;
    float endWorldHeight = rayEnd.y + cameraPosition.y;
    if (startLightRayLength == -1.0) {
        startLightRayLength = max(63.0 - startWorldHeight, 0.0) * rcpShadowY;
    }
    if (endLightRayLength == -1.0) {
        endLightRayLength = max(63.0 - endWorldHeight, 0.0) * rcpShadowY;
    }

    vec3 rayDiff = rayEnd - rayStart;
    float totalRayLength = length(rayDiff);
    vec3 rayDir = rayDiff / totalRayLength;
    float phaseCosTheta = dot(rayDir, uval_shadowLightDirWorld);
    float phaseV = phase_water(phaseCosTheta);

    vec3 inSctrInt = volumetrics_intergrateScatteringLerpLightOpticalDepth(
        WATER_SCATTERING,
        WATER_EXTINCTION,
        totalRayLength,
        startLightRayLength,
        endLightRayLength
    );

    vec3 inSctrIntMS = volumetrics_intergrateScatteringLerpLightOpticalDepth(
        WATER_SCATTERING,
        WATER_EXTINCTION,
        sqrt(totalRayLength + 4.0), // Make the "water body size" grow slower, also make it starts from 2
        startLightRayLength,
        endLightRayLength
    );

    vec3 totalInSctr = vec3(0.0);

    vec2 shadowSample = atmosphere_sample_shadow(shadowStart, shadowEnd, jitter, totalRayLength, startLightRayLength, endLightRayLength);
    float shadowIsSun = float(all(equal(sunPosition, shadowLightPosition)));
    float midPointWorldHeight = (startWorldHeight + endWorldHeight) * 0.5;
    float atmHeight = atmosphere_height(atmosphere, midPointWorldHeight);
    const vec3 UP_VECTOR = vec3(0.0, 1.0, 0.0);

    // [EPI20] and [WDT22]
    vec3 vMs = inSctrIntMS / (1.0 - inSctrIntMS) * UNIFORM_PHASE;

    {
        float cosZenith = dot(UP_VECTOR, uval_sunDirWorld);
        vec3 atmT = atmospherics_air_lut_sampleTransmittance(atmosphere, cosZenith, atmHeight);
        vec2 shadow = mix(vec2(1.0), shadowSample, shadowIsSun);
        float shadowDirect = shadow.x * pow2(shadow.y);
        // TODO: better multiple scattering shadowing
        float shadowMS = (shadow.x * 0.5 + 0.5) * shadow.y;
        float sunT1 = phaseV * shadowDirect;
        vec3 sunT3 = atmT * SUN_ILLUMINANCE;
        vec3 irradiance = sunT1 + vMs * shadowMS; // direct (affected by shadow and phase) + multiple (ignores shadow and use uniform phase)
        irradiance *= sunT3; // apply sun irradiance to both direct and multiple
        totalInSctr += inSctrInt * irradiance;
    }

    {
        float cosZenith = dot(UP_VECTOR, uval_moonDirWorld);
        vec3 atmT = atmospherics_air_lut_sampleTransmittance(atmosphere, cosZenith, atmHeight);
        vec2 shadow = mix(vec2(1.0), shadowSample, 1.0 - shadowIsSun);
        float shadowDirect = shadow.x * pow2(shadow.y);
        float shadowMS = (shadow.x * 0.5 + 0.5) * shadow.y;
        float moonT1 = phaseV * shadowDirect;
        vec3 moonT3 = atmT * MOON_ILLUMINANCE;
        vec3 irradiance = moonT1 + vMs * shadowMS; // direct (affected by shadow and phase) + multiple (ignores shadow and use uniform phase)
        irradiance *= moonT3; // apply sun irradiance to both direct and multiple
        totalInSctr += inSctrInt * irradiance;
    }

    vec3 totalTransmittance = exp(-WATER_EXTINCTION * totalRayLength);

    result.inScattering = totalInSctr;
    result.transmittance = totalTransmittance;

    return result;
}

vec3 screenViewRaymarch_shadowPos(vec4 scenePos) {
    vec4 shadowCS = global_shadowProj * global_shadowRotationMatrix * global_shadowView * scenePos;
    return shadowCS.xyz / shadowCS.w * 0.5 + 0.5;
}

void screenViewRaymarch_sceneSegment(ivec2 texelPos, float startZ, float endZ, out vec4 originScene, out vec4 endScene) {
    vec2 screenPos = (vec2(texelPos) + 0.5) * uval_mainImageSizeRcp;
    originScene = gbufferModelViewInverse * vec4(coords_toViewCoord(screenPos, startZ, global_camProjInverse), 1.0);
    endScene = gbufferModelViewInverse * vec4(coords_toViewCoord(screenPos, max(endZ, -4096.0), global_camProjInverse), 1.0);
}

ScatteringResult raymarchScreenViewWater(ivec2 texelPos, float startZ, float endZ, uint steps, float noiseV) {
    ScatteringResult result = scatteringResult_init();

    ivec2 texePos2x2 = texelPos >> 1;
    //    TODO: Fixed lightmap coordinate-based multi-scattering factor
    //    float lmCoordSky = abs(unpackHalf2x16(transient_packedZN_fetch(texePos2x2 + ivec2(0, global_mipmapSizesI[1].y)).y).y);
    float lmCoordSky = 1.0;
    float multiSctrFactor = max(lmCoordSky, linearStep(0.0, 240.0, float(eyeBrightnessSmooth.y)));

    vec4 originScene, endScene;
    screenViewRaymarch_sceneSegment(texelPos, startZ, endZ, originScene, endScene);
    vec3 startShadow = screenViewRaymarch_shadowPos(originScene);
    vec3 endShadow = screenViewRaymarch_shadowPos(endScene);

    result = raymarchWaterVolume(originScene.xyz, endScene.xyz, startShadow, endShadow, noiseV);

    return result;
}

ivec2 sliceSampleTexelPos(vec4 sliceEndPoints, uint sliceSampleIndex) {
    float sliceSampleP = float(sliceSampleIndex) / float(SETTING_SLICE_SAMPLES - 1);
    vec2 screenPos = mix(sliceEndPoints.xy, sliceEndPoints.zw, sliceSampleP) * 0.5 + 0.5;
    return ivec2(clamp(screenPos * uval_mainImageSize, vec2(0.5), vec2(uval_mainImageSize - 0.5)));
}

void main() {
    ivec2 imgSizei = ivec2(SETTING_EPIPOLAR_SLICES, SETTING_SLICE_SAMPLES);
    vec2 imgSize = vec2(SETTING_EPIPOLAR_SLICES, SETTING_SLICE_SAMPLES);
    uint sliceIndex = gl_WorkGroupID.x;
    vec4 sliceEndPoints = uintBitsToFloat(persistent_epipolarData_fetch(ivec2(sliceIndex, 0)));

    uint cond = uint(isValidScreenLocation(sliceEndPoints.xy)) | uint(isValidScreenLocation(sliceEndPoints.zw));

    if (bool(cond)) {
        {
            vec2 screenPos = mix(sliceEndPoints.xy, sliceEndPoints.zw, 0.5) * 0.5 + 0.5;
            screenViewRaymarch_init(screenPos);
        }
        for (uint i = 0; i < LOOP_COUNT; i++) {
            ivec2 texelPosI = sliceSampleTexelPos(sliceEndPoints, gl_LocalInvocationID.y + i * WORK_GROUP_SIZE);
            vec2 layerViewZ = -abs(uintBitsToFloat(transient_translucentZLayer2_fetch(texelPosI).xy));
            if (layerViewZ.x > -FLT_MAX) {
                vec4 originScene, endScene;
                screenViewRaymarch_sceneSegment(texelPosI, layerViewZ.x, layerViewZ.y, originScene, endScene);
                screenViewRaymarch_reserve(screenViewRaymarch_shadowPos(originScene), screenViewRaymarch_shadowPos(endScene));
            }
        }
        screenViewRaymarch_fill();
        for (uint i = 0; i < LOOP_COUNT; i++) {
            uint sliceSampleIndex = gl_LocalInvocationID.y + i * WORK_GROUP_SIZE;
            ivec2 texelPosI = sliceSampleTexelPos(sliceEndPoints, sliceSampleIndex);
            float noiseV = rand_stbnVec1(ivec2(gl_GlobalInvocationID.x, sliceSampleIndex), frameCounter);

            vec2 layerViewZ = -abs(uintBitsToFloat(transient_translucentZLayer2_fetch(texelPosI).xy));
            ScatteringResult result = scatteringResult_init();

            if (layerViewZ.x > -FLT_MAX) {
                result = raymarchScreenViewWater(
                    texelPosI,
                    layerViewZ.x,
                    layerViewZ.y,
                    SETTING_LIGHT_SHAFT_SAMPLES,
                    noiseV
                );
            }

            result.inScattering = clamp(result.inScattering, 0.0, FP16_MAX);
            uvec4 outputData;
            packEpipolarData(outputData, result, texelPosI);
            ivec2 writeTexelPos = ivec2(gl_GlobalInvocationID.x, sliceSampleIndex + 1u);
            writeTexelPos.y += int(SETTING_SLICE_SAMPLES);
            persistent_epipolarData_store(writeTexelPos, outputData);
        }
    } else {
        ivec2 texelPos = ivec2(65535);
        ScatteringResult result = scatteringResult_init();
        uvec4 outputData;
        packEpipolarData(outputData, result, texelPos);
        for (uint i = 0; i < LOOP_COUNT; i++) {
            ivec2 writeTexelPos = ivec2(gl_GlobalInvocationID.xy);
            writeTexelPos.y += int(1u + i * WORK_GROUP_SIZE + SETTING_SLICE_SAMPLES);
            persistent_epipolarData_store(writeTexelPos, outputData);
        }
    }
}