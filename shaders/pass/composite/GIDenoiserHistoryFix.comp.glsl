#extension GL_KHR_shader_subgroup_ballot : enable

#include "/techniques/gi/Common.glsl"
#include "/techniques/HiZCheck.glsl"
#include "/util/Colors.glsl"
#include "/util/GBufferData.glsl"
#include "/util/Rand.glsl"
#include "/util/Sampling.glsl"
#include "/util/ThreadGroupTiling.glsl"
#include "/util/Dither.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);

layout(rgba16f) uniform writeonly image2D uimg_temp1;
layout(rgba16f) uniform writeonly image2D uimg_temp2;
layout(rgba16f) uniform writeonly image2D uimg_temp3;
layout(rgba16f) uniform writeonly image2D uimg_rgba16f;
layout(rgba8) uniform writeonly image2D uimg_rgba8;
#ifdef SETTING_DENOISER_SPATIAL
layout(rgba32ui) uniform restrict writeonly uimage2D uimg_rgba32ui;
#endif
layout(rgba8) uniform restrict writeonly image2D uimg_temp5;

#ifndef SETTING_DENOISER_SPATIAL
layout(rgb10_a2) uniform writeonly image2D uimg_rgb10_a2;
layout(r32f) uniform writeonly image2D uimg_r32f;

void storeHistorySurfaceData(ivec2 texelPos, float viewZ) {
    history_viewZ_store(texelPos, vec4(viewZ));

    if (viewZ > -65536.0) {
        vec3 geomNormal = transient_geomViewNormal_fetch(texelPos).xyz;
        vec3 normal = transient_viewNormal_fetch(texelPos).xyz;
        float roughness = max(pow2(transient_specularPBRData_fetch(texelPos).r), 0.001);

        history_geomViewNormal_store(texelPos, vec4(geomNormal, 0.0));
        history_viewNormal_store(texelPos, vec4(normal, 0.0));
        history_roughness_store(texelPos, vec4(roughness, 0.0, 0.0, 0.0));
    } else {
        history_geomViewNormal_store(texelPos, vec4(0.0));
        history_viewNormal_store(texelPos, vec4(0.0));
        history_roughness_store(texelPos, vec4(0.0));
    }
}
#endif

shared vec2 shared_variance[20][20];

void loadSharedVariance(uvec2 groupOriginTexelPos, uint index) {
    if (index < 400u) {
        uvec2 sharedXY = uvec2(index % 20u, index / 20u);
        ivec2 srcXY = clamp(ivec2(groupOriginTexelPos) + ivec2(sharedXY) - 2, ivec2(0), uval_renderImageSizeI - 1);
        shared_variance[sharedXY.y][sharedXY.x] = transient_gi_variance_fetch(srcXY).xy;
    }
}

#ifdef SETTING_DENOISER_FAST_HISTORY_CLAMPING
// Shared memory with padding for 5x5 tap (-2 to +2)
// Each work group is 16x16, need +2 padding on each side for 5x5 taps
shared uvec4 shared_YCoCgData[20][20];

void loadSharedDataMoments(uvec2 groupOriginTexelPos, uint index) {
    if (index < 400u) { // 20 * 20 = 400
        uvec2 sharedXY = uvec2(index % 20u, index / 20u);
        ivec2 srcXY = ivec2(groupOriginTexelPos) + ivec2(sharedXY) - 2;
        vec4 diffData = transient_gi2Reprojected_fetch(srcXY);
        vec4 specData = transient_gi4Reprojected_fetch(srcXY);

        if (all(greaterThanEqual(sharedXY, uvec2(2u))) && all(lessThan(sharedXY, uvec2(18u)))) {
            history_gi2_store(srcXY, diffData);
            history_gi4_store(srcXY, specData);
        }

        vec3 neighborDiff = diffData.xyz;
        vec3 neighborSpec = specData.xyz;
        vec3 neighborDiffYCoCg = colors_RGBToYCoCg(neighborDiff);
        vec3 neighborSpecYCoCg = colors_RGBToYCoCg(neighborSpec);

        uvec4 packedData;
        packedData.xy = packHalf4x16(vec4(neighborDiffYCoCg, 0.0));
        packedData.zw = packHalf4x16(vec4(neighborSpecYCoCg, specData.w));
        shared_YCoCgData[sharedXY.y][sharedXY.x] = packedData;
    }
}

vec3 _clipAABB(vec3 avg, vec3 sigma, vec3 color) {
    vec3 dir = color - avg;
    vec3 rayT = abs(dir / max(sigma, vec3(1e-7)));
    float tMax = max(mmax3(rayT), 1.0);
    return avg + dir / tMax;
}

vec3 _clampColor(vec3 colorRGB, vec3 moment1YCoCG, vec3 moment2YCoCG, float clampingThreshold) {
    vec3 mean = moment1YCoCG;
    vec3 variance = max(moment2YCoCG - moment1YCoCG * moment1YCoCG, 0.0);
    vec3 stddev = sqrt(abs(variance)) * clampingThreshold;
    vec3 colorYCoCG = colors_RGBToYCoCg(colorRGB);
    colorYCoCG = _clipAABB(mean, stddev * clampingThreshold, colorYCoCG);
    return colors_YCoCgToRGB(colorYCoCG);
}
#else
shared float shared_specHitDistance[20][20];

void loadSharedDataMoments(uvec2 groupOriginTexelPos, uint index) {
    if (index < 400u) { // 20 * 20 = 400
        uvec2 sharedXY = uvec2(index % 20u, index / 20u);
        ivec2 srcXY = ivec2(groupOriginTexelPos) + ivec2(sharedXY) - 2;
        srcXY = clamp(srcXY, ivec2(0), ivec2(uval_renderImageSize - 1));

        vec4 diffData = transient_gi2Reprojected_fetch(srcXY);
        vec4 specData = transient_gi4Reprojected_fetch(srcXY);

        if (all(greaterThanEqual(sharedXY, uvec2(2u))) && all(lessThan(sharedXY, uvec2(18u)))) {
            history_gi2_store(srcXY, diffData);
            history_gi4_store(srcXY, specData);
        }

        shared_specHitDistance[sharedXY.y][sharedXY.x] = specData.w > 0.0 ? specData.w : GI_MAX_HIT_DISTANCE;
    }
}
#endif

void main() {
    uvec2 swizzledWGPos;
    if (!threadGroupTiling_lookup(swizzledWGPos)) return;
    uvec2 workGroupOrigin = swizzledWGPos << 4u;
    uint threadIdx = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uvec2 mortonPos = morton_8bDecode(threadIdx);
    uvec2 mortonGlobalPosU = workGroupOrigin + mortonPos;
    ivec2 texelPos = ivec2(mortonGlobalPosU);
    #ifdef SETTING_DENOISER_SPATIAL
    if (all(lessThan(texelPos, uval_mainImageSizeI))) {
        vec3 geometric = transient_geomViewNormal_fetch(texelPos).rgb;
        vec3 shading = transient_viewNormal_fetch(texelPos).rgb;
        vec4 specular = transient_specularPBRData_fetch(texelPos);
        float depth = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).r;
        uvec3 g = uvec3(roundEven(geometric * 1023.0));
        uvec3 n = uvec3(roundEven(shading * 1023.0));
        transient_gi_blurTap_store(texelPos, uvec4(
            g.x | (g.y << 10u) | (g.z << 20u), n.x | (n.y << 10u) | (n.z << 20u),
            packUnorm4x8(specular), floatBitsToUint(depth)));
    }
    #endif
    history_edgeMask_store(texelPos, transient_edgeMaskDilated_fetch(texelPos));

    if (hiz_groupGroundCheck(swizzledWGPos, 4)) {
        loadSharedDataMoments(workGroupOrigin, gl_LocalInvocationIndex);
        loadSharedDataMoments(workGroupOrigin, gl_LocalInvocationIndex + 256u);
        loadSharedVariance(workGroupOrigin, gl_LocalInvocationIndex);
        loadSharedVariance(workGroupOrigin, gl_LocalInvocationIndex + 256u);
        barrier();

        if (all(lessThan(texelPos, uval_renderImageSizeI))) {
            float viewZ = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).x;
            #ifndef SETTING_DENOISER_SPATIAL
            storeHistorySurfaceData(texelPos, viewZ);
            #endif

            if (viewZ > -65536.0) {
                // No need to load fast colors here because they are already in the shared memory
                GIHistoryData historyData = gi_historyData_init();
                gi_historyData_unpack1(historyData, transient_gi1Reprojected_fetch(texelPos));
                gi_historyData_unpack3(historyData, transient_gi3Reprojected_fetch(texelPos));
                gi_historyData_unpack5(historyData, history_gi5_fetch(texelPos));

                float historyLengthInt = historyData.realHistoryLength * TOTAL_HISTORY_LENGTH;
                // 0.0 = Full fix, 1.0 = No fix
                float historyFixMix = pow2(linearStep(1.0, 4.0, historyLengthInt));
                #if SETTING_DEBUG_OUTPUT
                //imageStore(uimg_temp1, texelPos, 1.0 - historyFixMix.xxxx);
                #endif

                #ifdef SETTING_DENOISER_HISTORY_FIX
                if (historyFixMix < 1.0) {
                    vec2 texelPos0 = vec2(texelPos) + 0.5;
                    vec3 geomNormal0 = normalize(transient_geomViewNormal_fetch(texelPos).xyz * 2.0 - 1.0);
                    float viweZ0 = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).x;
                    float perceptualRoughness = transient_specularPBRData_fetch(texelPos).r;
                    float specMaxMip = mix(3.0, 6.0, perceptualRoughness);

                    vec4 diffWeightedSum = vec4(0.0);
                    vec3 specWeightedSum = vec3(0.0);
                    float diffWeightSum = 0.0;
                    float specWeightSum = 0.0;

                    const float baseReductionFactor = ldexp(1.0, -12);

                    for (int mip = 6; mip >= 3; mip--) {
                        ivec2 stbnPos = ivec2(texelPos0 + rand_r2Seq2(mip) * 128.0);
                        vec2 stbnRand = rand_stbnVec2(stbnPos, RANDOM_FRAME);
                        vec2 texelPosMip = ldexp(texelPos0, ivec2(-mip)) + stbnRand - 0.5;

                        ivec4 giMipTile = global_mipmapTileCeil[mip];

                        vec2 texelPosMipTile = clamp(texelPosMip, vec2(1.5), vec2(giMipTile.zw) - vec2(1.5));
                        texelPosMipTile += vec2(giMipTile.xy);
                        vec2 screenPosMipTile = texelPosMipTile * uval_renderImageSizeRcp;

                        vec4 mipDiff = transient_gi_diffMip_sample(render_atlasSampleUV(screenPosMipTile));

                        ivec4 hizTile = global_hizTiles[mip];
                        vec2 hiZReadPos = hizTile.xy + ivec2(texelPosMip);
                        vec4 hiZData = texelFetch(usam_hiz, ivec2(hiZReadPos), 0);
                        vec4 geomNormalMipRaw = transient_geomNormalMip_sample(render_atlasSampleUV(screenPosMipTile));

                        float geomNormalBaseWeight = ldexp(0.1 + 0.5 * pow2(historyFixMix), mip + SETTING_DENOISER_HISTORY_FIX_NORMAL_WEIGHT);
                        float zBaseWeight = max(2.0, abs(viweZ0)) * ldexp(4.0 + 24.0 * pow2(1.0 - historyFixMix), -(mip + SETTING_DENOISER_HISTORY_FIX_DEPTH_WEIGHT));

                        vec3 geomNormalMip = geomNormalMipRaw.xyz * 2.0 - 1.0;
                        float geomNormalLengthSq = saturate(lengthSq(geomNormalMip));
                        float geomNormalDot = dot(geomNormal0, geomNormalMip * inversesqrt(geomNormalLengthSq));
                        float geomNormalWeight = geomNormalLengthSq * pow2(saturate(geomNormalDot));
                        geomNormalWeight = pow(geomNormalWeight, geomNormalBaseWeight);

                        float hiZMin = coords_reversedZToViewZ(hiZData.x, nearPlane);
                        float hiZMax = coords_reversedZToViewZ(hiZData.y, nearPlane);
                        float maxZWeight = zBaseWeight / (zBaseWeight + abs(hiZMax - viweZ0));
                        float minZWeight = zBaseWeight / (zBaseWeight + abs(hiZMin - viweZ0));

                        float sampleWeight = 1.0;
                        sampleWeight *= geomNormalWeight;
                        sampleWeight *= maxZWeight;
                        sampleWeight *= minZWeight;

                        float diffReductionFactor = baseReductionFactor / (baseReductionFactor + diffWeightSum);
                        float diffSampleWeight = sampleWeight * diffReductionFactor;
                        diffWeightedSum += mipDiff * diffSampleWeight;
                        diffWeightSum += diffSampleWeight;

                        float specMipWeight = saturate(specMaxMip - float(mip) + 1.0);
                        if (specMipWeight > 0.0) {
                            vec4 mipSpec = transient_gi_specMip_sample(render_atlasSampleUV(screenPosMipTile));
                            // Leave the unfilled weight for finer mips, including fractional mip transitions.
                            float specSampleWeight = sampleWeight * specMipWeight * (1.0 - saturate(specWeightSum)) * mipSpec.a;
                            specWeightedSum += mipSpec.rgb * specSampleWeight;
                            specWeightSum += specSampleWeight;
                        }
                    }

                    if (diffWeightSum > 1e-16) {
                        float rcpWeightSum = 1.0 / diffWeightSum;
                        diffWeightedSum *= rcpWeightSum;

                        diffWeightedSum = max(diffWeightedSum, vec4(0.0));

                        historyData.diffuseColor = mix(diffWeightedSum.rgb, historyData.diffuseColor, historyFixMix);
                    }
                    if (specWeightSum > 1e-16) {
                        vec3 specReconstructed = max(specWeightedSum / specWeightSum, vec3(0.0));
                        float specFixStrength = (1.0 - historyFixMix) * perceptualRoughness;
                        historyData.specularColor = mix(historyData.specularColor, specReconstructed, specFixStrength);
                    }
                }
                #endif

                barrier();
                #ifdef SETTING_DENOISER_SPATIAL
                float filteredSpecHitDistance = GI_MAX_HIT_DISTANCE;
                #endif
                float ditherNoise = rand_stbnVec1(rand_newStbnPos(texelPos, 2u), frameCounter);
                #ifdef SETTING_DENOISER_FAST_HISTORY_CLAMPING
                {
                    vec3 diffMoment1 = vec3(0.0);
                    vec3 diffMoment2 = vec3(0.0);
                    vec3 specMoment1 = vec3(0.0);
                    vec3 specMoment2 = vec3(0.0);

                    ivec2 localPos = ivec2(mortonPos) + 2; // +2 for padding
                    // 5x5 neighborhood using shared memory
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            ivec2 samplePos = localPos + ivec2(dx, dy);
                            uvec4 packedData = shared_YCoCgData[samplePos.y][samplePos.x];
                            vec4 diffData = unpackHalf4x16(packedData.xy);
                            vec4 specData = unpackHalf4x16(packedData.zw);
                            vec3 neighborDiffYCoCg = diffData.xyz;
                            vec3 neighborSpecYCoCg = specData.xyz;

                            diffMoment1 += neighborDiffYCoCg;
                            diffMoment2 += neighborDiffYCoCg * neighborDiffYCoCg;
                            specMoment1 += neighborSpecYCoCg;
                            specMoment2 += neighborSpecYCoCg * neighborSpecYCoCg;
                            #ifdef SETTING_DENOISER_SPATIAL
                            filteredSpecHitDistance = min(filteredSpecHitDistance, specData.w);
                            #endif
                        }
                    }
                    diffMoment1 /= 25.0;
                    diffMoment2 /= 25.0;
                    specMoment1 /= 25.0;
                    specMoment2 /= 25.0;

                    float totalLen = historyData.realHistoryLength * TOTAL_HISTORY_LENGTH;
                    float decayFactor = linearStep(SETTING_DENOISER_FAST_HISTORY_LENGTH * 2.0, 1.0, totalLen);

                    float diffClampingThreshold = mix(2.0, 4.0, pow2(decayFactor));
                    vec3 diffClamped = _clampColor(historyData.diffuseColor, diffMoment1, diffMoment2, diffClampingThreshold);
                    diffClamped = mix(historyData.diffuseColor, diffClamped, historyFixMix);
                    historyData.diffuseColor = diffClamped;

                    #ifdef SETTING_DENOISER_SPATIAL
                    vec3 diffInput = vec3(historyData.diffuseColor);
                    diffInput = dither_fp16(diffInput, ditherNoise);
                    transient_gi_blurDiff2_store(texelPos, vec4(diffInput, 0.0));
                    #else
                    transient_gi_diffShadingOutput_store(texelPos, vec4(historyData.diffuseColor, 0.0));
                    vec4 packedData1 = gi_historyData_pack1(historyData);
                    packedData1 = dither_fp16(packedData1, ditherNoise);
                    history_gi1_store(texelPos, packedData1);
                    #endif

                    float specClampingThreshold = mix(2.0, 4.0, pow2(decayFactor));
                    vec3 specClamped = _clampColor(historyData.specularColor, specMoment1, specMoment2, specClampingThreshold);
                    specClamped = mix(historyData.specularColor, specClamped, historyFixMix);
                    historyData.specularColor = specClamped;

                    #ifdef SETTING_DENOISER_SPATIAL
                    vec3 specInput = vec3(historyData.specularColor);
                    specInput = dither_fp16(specInput, ditherNoise);
                    transient_gi_blurSpec2_store(texelPos, vec4(specInput, 0.0));
                    #else
                    transient_gi_specShadingOutput_store(texelPos, vec4(historyData.specularColor, 0.0));
                    vec4 packedData3 = gi_historyData_pack3(historyData);
                    packedData3 = dither_fp16(packedData3, ditherNoise);
                    history_gi3_store(texelPos, packedData3);
                    #endif

                    vec4 packedData5 = gi_historyData_pack5(historyData);
                    packedData5 = dither_u8(packedData5, ditherNoise);
                    #ifdef SETTING_DENOISER_SPATIAL
                    transient_gi5Reprojected_store(texelPos, packedData5);
                    #else
                    history_gi5_store(texelPos, packedData5);
                    #endif
                }
                #else
                {
                    vec4 packedData5 = gi_historyData_pack5(historyData);
                    packedData5 = dither_u8(packedData5, ditherNoise);
                    #ifdef SETTING_DENOISER_SPATIAL
                    transient_gi5Reprojected_store(texelPos, packedData5);
                    #else
                    history_gi5_store(texelPos, packedData5);
                    #endif

                    #ifdef SETTING_DENOISER_SPATIAL
                    ivec2 localPos = ivec2(mortonPos) + 2; // +2 for padding
                    // 5x5 neighborhood using shared memory
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            ivec2 samplePos = localPos + ivec2(dx, dy);
                            float hitDistance = shared_specHitDistance[samplePos.y][samplePos.x];
                            filteredSpecHitDistance = min(filteredSpecHitDistance, hitDistance);
                        }
                    }
                    vec3 diffInput = historyData.diffuseColor;
                    diffInput = dither_fp16(diffInput, ditherNoise);
                    transient_gi_blurDiff2_store(texelPos, vec4(diffInput, .00));
                    vec3 specInput = historyData.specularColor;
                    specInput = dither_fp16(specInput, ditherNoise);
                    transient_gi_blurSpec2_store(texelPos, vec4(specInput, .00));
                    #else
                    transient_gi_diffShadingOutput_store(texelPos, vec4(historyData.diffuseColor, 0.0));
                    vec4 packedData1 = gi_historyData_pack1(historyData);
                    packedData1 = dither_fp16(packedData1, ditherNoise);
                    history_gi1_store(texelPos, packedData1);

                    transient_gi_specShadingOutput_store(texelPos, vec4(historyData.specularColor, 0.0));
                    vec4 packedData3 = gi_historyData_pack3(historyData);
                    packedData3 = dither_fp16(packedData3, ditherNoise);
                    history_gi3_store(texelPos, packedData3);
                    #endif
                }
                #endif
                vec2 blurGuidance = vec2(0.0);
                #ifdef SETTING_DENOISER_SPATIAL
                float shadowScale = pow(1.0 - saturate(historyData.shadowHint), 2.0 * sqrt(historyData.historyLength));
                float specDistanceScale = smoothstep(0.0, 1.0, filteredSpecHitDistance / (filteredSpecHitDistance + 5.0));
                float specHistoryExponent = 0.5 * (1.0 - pow4(1.0 - historyData.specularHistoryLength));
                specDistanceScale = pow(max(specDistanceScale, 0.0001), specHistoryExponent);
                blurGuidance = vec2(shadowScale, specDistanceScale);
                #if SETTING_DEBUG_OUTPUT
                imageStore(uimg_temp5, texelPos, vec4(historyData.shadowHint));
                #endif
                #endif

                vec2 filteredVariance = vec2(0.0);
                ivec2 varianceLocalPos = ivec2(mortonPos) + 2;
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        ivec2 samplePos = varianceLocalPos + ivec2(dx, dy);
                        float weight = float((3 - abs(dx)) * (3 - abs(dy)));
                        filteredVariance += shared_variance[samplePos.y][samplePos.x] * weight;
                    }
                }
                filteredVariance /= 81.0;
                vec2 fastLuminance = vec2(
                    colors_colorspaces_luma(COLORS_WORKING_COLORSPACE, transient_gi2Reprojected_fetch(texelPos).rgb),
                    colors_colorspaces_luma(COLORS_WORKING_COLORSPACE, transient_gi4Reprojected_fetch(texelPos).rgb)
                );
                vec2 luminanceSquared = pow2(fastLuminance);
                vec2 varianceFactor = 1.0 - luminanceSquared * safeRcp(luminanceSquared + filteredVariance * 0.05);
                transient_gi_blurGuidance_store(texelPos, vec4(blurGuidance, varianceFactor));
            }
        }
    }
}
