/*
    References:
        [ZHD20] Zhdan, Dmitry. "Fast Denoising With Self-Stabilizing Recurrent Blurs". GDC 2020.
            https://www.gdcvault.com/play/1026701/Fast-Denoising-With-Self-Stabilizing
            https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s22699-fast-denoising-with-self-stabilizing-recurrent-blurs.pdf
        [ZHD21] Zhdan, Dmitry. "ReBLUR: A Hierarchical Recurrent Denoiser". Ray Tracing Gems II. 2021.
            https://link.springer.com/content/pdf/10.1007/978-1-4842-7185-8_49.pdf
*/

#include "Common.glsl"
#include "/techniques/HiZCheck.glsl"
#include "/util/Rand.glsl"
#include "/util/Coords.glsl"
#include "/util/Mat2.glsl"
#include "/util/Dither.glsl"
#include "/util/ThreadGroupTiling.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(1.0, 1.0);

layout(rgba16f) uniform restrict writeonly image2D uimg_rgba16f;
layout(rgba8) uniform restrict writeonly image2D uimg_rgba8;
layout(rgba16f) uniform restrict writeonly image2D uimg_temp1;
layout(rgba16f) uniform image2D uimg_temp3;
layout(rgb10_a2) uniform restrict writeonly image2D uimg_rgb10_a2;
layout(r32f) uniform restrict writeonly image2D uimg_r32f;

struct GeomData {
    vec3 geomNormal;
    vec3 normal;
    vec3 viewPos;
    float roughness;
    float dielectric;
};

GeomData _gi_readGeomData(ivec2 texelPos, vec2 screenPos) {
    GeomData geomData;
    float viewZ = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).r;
    geomData.viewPos = coords_toViewCoord(screenPos, viewZ, global_camProjInverse);
    geomData.geomNormal = transient_geomViewNormal_fetch(texelPos).xyz * 2.0 - 1.0;
    geomData.normal = transient_viewNormal_fetch(texelPos).xyz * 2.0 - 1.0;
    vec4 specularPBRData = transient_specularPBRData_fetch(texelPos);
    geomData.roughness = max(pow2(specularPBRData.x), 0.001);
    geomData.dielectric = specularPBRData.y;
    return geomData;
}

vec3 gi_unpackTapNormal(uint bits) {
    uvec3 channels = (uvec3(bits) >> uvec3(0u, 10u, 20u)) & 1023u;
    vec3 code = vec3(channels);
    // The residual of the rounded reciprocal reproduces texture-unit UNORM rounding.
    vec3 normalized = fma(code, vec3(1.0 / 1023.0), code * 9.1038375e-13);
    return normalized * 2.0 - 1.0;
}

GeomData gi_readTap(ivec2 texelPos, vec2 screenPos) {
    uvec4 tapWords = transient_gi_blurTap_fetch(texelPos);
    GeomData tap;
    float depth = uintBitsToFloat(tapWords.w);
    // At UV 1 the atlas clamps, while the original full-screen depth fetch uses the border texel coordinate.
    if (any(greaterThanEqual(uvec2(texelPos), uvec2(uval_mainImageSizeI)))) {
        depth = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).r;
    }
    tap.viewPos = coords_toViewCoord(screenPos, depth, global_camProjInverse);
    tap.geomNormal = gi_unpackTapNormal(tapWords.x);
    tap.normal = gi_unpackTapNormal(tapWords.y);
    vec2 code = vec2(uvec2(tapWords.z, tapWords.z >> 8u) & 255u);
    // Apply the same reciprocal correction to the two UNORM8 material channels.
    vec2 specular = fma(code, vec2(1.0 / 255.0), code * -2.3191758e-10);
    tap.roughness = max(pow2(specular.x), 0.001);
    tap.dielectric = specular.y;
    return tap;
}

vec4 _gi_readDiff(ivec2 texelPos) {
    #if GI_DENOISE_PASS == 1
    return transient_gi_blurDiff2_fetch(texelPos);
    #elif GI_DENOISE_PASS == 2
    return transient_gi_blurDiff1_fetch(texelPos);
    #endif
}

vec4 _gi_readSpec(ivec2 texelPos) {
    #if GI_DENOISE_PASS == 1
    return transient_gi_blurSpec2_fetch(texelPos);
    #elif GI_DENOISE_PASS == 2
    return transient_gi_blurSpec1_fetch(texelPos);
    #endif
}

// Edge weights are summed in log2 space so each sample needs a single exp2.
float normalWeightLog2(GeomData a, GeomData b, float factor) {
    float geomNormalDot = saturate(dot(a.geomNormal, b.geomNormal));
    float normalDot = saturate(dot(a.normal, b.normal));
    return factor * log2(pow4(geomNormalDot) * normalDot);
}

float planeDistanceWeightLog2(vec3 posA, vec3 normalA, vec3 posB, vec3 normalB, float factor) {
    float planeDistance = gi_planeDistance(posA, normalA, posB, normalB);
    return factor * pow2(planeDistance);
}

vec3 getSpecularDominantDirection(vec3 N, vec3 V, float roughness) {
    float f = (1.0 - roughness) * (sqrt(1.0 - roughness) + roughness);
    vec3 R = reflect(-V, N);
    return normalize(mix(N, R, f));
}

void getSpecularKernelBasis(
    vec3 viewPos, vec3 N, float roughness, float worldRadius,
    float hitDistFactor, float accumFactor,
    out vec3 T, out vec3 B
) {
    vec3 V = -normalize(viewPos);
    vec3 D = getSpecularDominantDirection(N, V, roughness);

    float bentFactor = sqrt(hitDistFactor);
    vec3 bentD = normalize(mix(N, D, bentFactor));

    vec3 R = reflect(-bentD, N);
    T = cross(N, R);
    if (dot(T, T) < 0.000001) {
        vec3 fallbackAxis = abs(N.y) < 0.999
            ? vec3(0.0, 1.0, 0.0)
            : vec3(1.0, 0.0, 0.0);
        T = cross(N, fallbackAxis);
    }
    T = normalize(T);
    B = cross(R, T);

    float NoD = saturate(dot(N, D));
    float skewFactor = mix(0.25 + 0.75 * roughness, 1.0, NoD);
    skewFactor = mix(skewFactor, 1.0, pow2(accumFactor));
    skewFactor = mix(1.0, skewFactor, bentFactor);

    T *= worldRadius * skewFactor;
    B *= worldRadius / skewFactor;
}

void main() {
    uint workGroupIdx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uvec2 swizzledWGPos = ssbo_threadGroupTiling[workGroupIdx];
    uvec2 workGroupOrigin = swizzledWGPos << 4u;
    uint threadIdx = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uvec2 mortonPos = morton_8bDecode(threadIdx);
    uvec2 mortonGlobalPosU = workGroupOrigin + mortonPos;
    ivec2 texelPos = ivec2(mortonGlobalPosU);

    if (hiz_groupGroundCheckSubgroup(swizzledWGPos, 4)) {
        vec2 centerScreenPos = coords_texelToUV(texelPos, uval_mainImageSizeRcp);
        GeomData centerGeomData = _gi_readGeomData(texelPos, centerScreenPos);
        #if GI_DENOISE_PASS == 2
        history_viewZ_store(texelPos, vec4(centerGeomData.viewPos.z));
        history_roughness_store(texelPos, vec4(centerGeomData.roughness, 0.0, 0.0, 0.0));
        #endif

        vec3 baseKernelRadius = GI_DENOISE_BLUR_RADIUS;
        vec2 blurJitter = rand_stbnVec2(texelPos + GI_DENOISE_RAND_NOISE_OFFSET, frameCounter);

        if (centerGeomData.viewPos.z > -65536.0) {
            #if GI_DENOISE_PASS == 2
            history_geomViewNormal_store(texelPos, vec4(centerGeomData.geomNormal * 0.5 + 0.5, 0.0));
            history_viewNormal_store(texelPos, vec4(centerGeomData.normal * 0.5 + 0.5, 0.0));
            #endif

            vec4 blurGuidance = transient_gi_blurGuidance_fetch(texelPos);

            vec4 historyData5 = transient_gi5Reprojected_fetch(texelPos);
            float diffHistoryLength = max(historyData5.x * TOTAL_HISTORY_LENGTH, 1.0);
            float specHistoryLength = max(historyData5.y * TOTAL_HISTORY_LENGTH, 1.0);
            vec2 varianceFactor = blurGuidance.zw;
            float diffuseMaterialExponent = transient_gi_diffuseBlurExponent_fetch(texelPos).x;
            // Geometry rejection follows accumulated history, independently of radiance noise.
            float diffHistoryFactor = pow(rcp(1.0 + pow2(0.1 * diffHistoryLength)), diffuseMaterialExponent);
            float specHistoryFactor = rcp(1.0 + pow2(0.1 * specHistoryLength));
            float diffFilterHistory = mix(diffHistoryLength, 1.0, varianceFactor.x);
            float specFilterHistory = mix(specHistoryLength, 1.0, varianceFactor.y);
            float diffRadiusScale = pow(rcp(1.0 + pow2(0.1 * diffFilterHistory)), diffuseMaterialExponent);
            float specRadiusScale = rcp(1.0 + pow2(0.1 * specFilterHistory));

            // Variance can enlarge the footprint without weakening shadow protection.
            float diffShadowScale = pow2(blurGuidance.x);
            float specDistanceScale = mix(pow2(blurGuidance.y) * 0.95 + 0.05, 1.0, varianceFactor.y);

            float16_t jitterR = float16_t(blurJitter.y);
            float angle = blurJitter.x * PI_2;
            float16_t rcpSamples = float16_t(1.0 / float(GI_DENOISE_SAMPLES));
            f16vec2 initialDir = f16vec2(cos(angle), sin(angle));

            // --- Diffuse loop: screen-space kernel with view-angle stretch ---
            if (centerGeomData.dielectric > 0.0) {
                float kernelRadius = baseKernelRadius.x;
                kernelRadius *= diffRadiusScale;
                kernelRadius = clamp(kernelRadius, baseKernelRadius.y, baseKernelRadius.z);
                kernelRadius *= diffShadowScale;
                kernelRadius = max(kernelRadius, baseKernelRadius.y * 0.5);
                #ifdef VOXY
                // The pixel minimum can span many blocks on LOD receivers.
                // Keep a one-block footprint there, with room for adjacent taps.
                if (texelFetch(usam_hiz, texelPos, 0).b < 0.0) {
                    float blockPixels = 0.5 * uval_mainImageSize.y * global_camProj[1][1] / -centerGeomData.viewPos.z;
                    kernelRadius = min(kernelRadius, max(1.5, blockPixels));
                }
                #endif
                float diffGeometryStrictness = 1.0 - diffHistoryFactor;

                vec3 V = normalize(-centerGeomData.viewPos);
                float NoV = abs(dot(centerGeomData.geomNormal, V));
                vec2 stretchFactor = mix(1.0 - abs(centerGeomData.geomNormal.xy), vec2(1.0), NoV);
                f16vec2 kernelRadius2 = f16vec2(kernelRadius * stretchFactor);

                float kernelConcentration = 0.69 + 32.0 * (1.0 - diffShadowScale);
                float16_t sigma = float16_t(-kernelConcentration);
                float baseNormalWeight = diffGeometryStrictness * 64.0 + 16.0;
                float basePlaneDistWeight = diffGeometryStrictness * -128.0 - 128.0;

                vec4 centerDiff = _gi_readDiff(texelPos);
                vec4 diffSum = centerDiff;
                float weightSum = 1.0;

                f16vec2 dir = initialDir;
                for (uint i = 0u; i < GI_DENOISE_SAMPLES; ++i) {
                    f16vec2 tempDir = dir;
                    dir.x = dot(tempDir, f16vec2(-0.737368878, -0.675490294));
                    dir.y = dot(tempDir, f16vec2(0.675490294, -0.737368878));
                    float16_t radialSample = (float16_t(i) + jitterR) * rcpSamples;
                    float16_t baseRadius = sqrt(radialSample);
                    f16vec2 offsetTexel = dir * (baseRadius * kernelRadius2);
                    vec2 sampleUV = centerScreenPos + vec2(offsetTexel) * uval_mainImageSizeRcp;
                    if (saturate(sampleUV) != sampleUV) {
                        sampleUV = _gi_mirrorUV(sampleUV);
                    }
                    float16_t kernelWeight = exp2(sigma * radialSample);
                    ivec2 sampleTexelPos = ivec2(sampleUV * uval_mainImageSize);

                    GeomData geomData = gi_readTap(sampleTexelPos, sampleUV);

                    float edgeWeightLog2 = normalWeightLog2(centerGeomData, geomData, baseNormalWeight);
                    edgeWeightLog2 += planeDistanceWeightLog2(
                        centerGeomData.viewPos,
                        centerGeomData.geomNormal,
                        geomData.viewPos,
                        geomData.geomNormal,
                        basePlaneDistWeight
                    );
                    float16_t edgeWeight = float16_t(geomData.dielectric * exp2(edgeWeightLog2));

                    float totalWeight = float(kernelWeight) * smoothstep(0.0, 1.0, float(edgeWeight));
                    if (GI_DENOISE_PASS == 2 || totalWeight != 0.0) {
                        vec4 diffSample = _gi_readDiff(sampleTexelPos);
                        diffSum += diffSample * totalWeight;
                        weightSum += totalWeight;
                    }
                }

                {
                    vec4 diffResult = diffSum * rcp(weightSum);

                    float ditherNoise = rand_stbnVec1(rand_newStbnPos(texelPos, 5u + GI_DENOISE_PASS), frameCounter);
                    diffResult = dither_fp16(diffResult, ditherNoise);

                    #if GI_DENOISE_PASS == 1
                    transient_gi_blurDiff1_store(texelPos, diffResult);

                    #elif GI_DENOISE_PASS == 2
                    transient_gi_diffShadingOutput_store(texelPos, diffResult);

                    vec4 packedData1 = transient_gi1Reprojected_fetch(texelPos);
                    packedData1.rgb = diffResult.rgb;
                    packedData1 = clamp(packedData1, 0.0, FP16_MAX);
                    history_gi1_store(texelPos, packedData1);
                    #endif
                }
            } else {
                #if GI_DENOISE_PASS == 1
                transient_gi_blurDiff1_store(texelPos, vec4(0.0));
                #elif GI_DENOISE_PASS == 2
                transient_gi_diffShadingOutput_store(texelPos, vec4(0.0));

                vec4 packedData1 = transient_gi1Reprojected_fetch(texelPos);
                packedData1.rgb = vec3(0.0);
                history_gi1_store(texelPos, packedData1);
                #endif
            }

            // --- Specular loop: world-space specular lobe kernel ---
            {
                float specGeometryStrictness = 1.0 - specHistoryFactor;

                float kernelRadius = baseKernelRadius.x;
                kernelRadius *= specRadiusScale;
                float roughnessHistoryFactor = pow(centerGeomData.roughness, 0.5 * historyData5.y);
                kernelRadius *= roughnessHistoryFactor;
                kernelRadius = clamp(kernelRadius, baseKernelRadius.y, baseKernelRadius.z);
                kernelRadius *= specDistanceScale;
                kernelRadius = max(kernelRadius, baseKernelRadius.y * 0.25);
                kernelRadius = min(kernelRadius, baseKernelRadius.z);
                float worldRadius = kernelRadius * abs(centerGeomData.viewPos.z) * uval_mainImageSizeRcp.y;
                vec3 specTFP32, specBFP32;
                getSpecularKernelBasis(
                    centerGeomData.viewPos,
                    centerGeomData.normal,
                    centerGeomData.roughness,
                    worldRadius,
                    specDistanceScale,
                    specRadiusScale,
                    specTFP32,
                    specBFP32
                );
                f16vec3 specT = f16vec3(specTFP32);
                f16vec3 specB = f16vec3(specBFP32);

                float sigmaFP32 = 0.69;
                sigmaFP32 += 8.0 - specDistanceScale * 8.0;
                sigmaFP32 += 0.025 * rcp(pow2(roughnessHistoryFactor));
                float16_t sigma = float16_t(-sigmaFP32);
                float baseNormalWeight = specGeometryStrictness * 64.0 + 256.0;
                float basePlaneDistWeight = specGeometryStrictness * -256.0 - 256.0;

                vec4 centerSpec = _gi_readSpec(texelPos);
                vec4 specSum = centerSpec;
                float weightSum = 1.0;

                f16vec2 dir = initialDir;
                for (uint i = 0u; i < GI_DENOISE_SAMPLES; ++i) {
                    f16vec2 tempDir = dir;
                    dir.x = dot(tempDir, f16vec2(-0.737368878, -0.675490294));
                    dir.y = dot(tempDir, f16vec2(0.675490294, -0.737368878));
                    float16_t radialSample = (float16_t(i) + jitterR) * rcpSamples;
                    float16_t baseRadius = sqrt(radialSample);

                    vec3 sampleView = centerGeomData.viewPos + vec3(specT * dir.x + specB * dir.y) * float(baseRadius);
                    vec4 sampleClip = global_camProj * vec4(sampleView, 1.0);
                    vec2 sampleUV = sampleClip.xy / sampleClip.w * 0.5 + 0.5;
                    if (saturate(sampleUV) != sampleUV) {
                        sampleUV = _gi_mirrorUV(sampleUV);
                    }
                    float16_t kernelWeight = exp2(sigma * radialSample);
                    ivec2 sampleTexelPos = ivec2(sampleUV * uval_mainImageSize);

                    GeomData geomData = gi_readTap(sampleTexelPos, sampleUV);

                    float edgeWeightLog2 = normalWeightLog2(centerGeomData, geomData, baseNormalWeight);
                    edgeWeightLog2 += planeDistanceWeightLog2(
                        centerGeomData.viewPos,
                        centerGeomData.geomNormal,
                        geomData.viewPos,
                        geomData.geomNormal,
                        basePlaneDistWeight
                    );
                    edgeWeightLog2 += gi_roughnessWeightLog2(centerGeomData.roughness, geomData.roughness);
                    float16_t edgeWeight = float16_t(exp2(edgeWeightLog2));

                    float totalWeight = float(kernelWeight) * smoothstep(0.0, 1.0, float(edgeWeight));
                    if (GI_DENOISE_PASS == 2 || totalWeight != 0.0) {
                        vec4 specSample = _gi_readSpec(sampleTexelPos);
                        specSum += specSample * totalWeight;
                        weightSum += totalWeight;
                    }
                }

                {
                    vec4 specResult = specSum * rcp(weightSum);

                    float ditherNoise = rand_stbnVec1(rand_newStbnPos(texelPos, 7u + GI_DENOISE_PASS), frameCounter);
                    specResult = dither_fp16(specResult, ditherNoise);

                    #if GI_DENOISE_PASS == 1
                    transient_gi_blurSpec1_store(texelPos, specResult);

                    #elif GI_DENOISE_PASS == 2
                    transient_gi_specShadingOutput_store(texelPos, specResult);

                    vec4 packedData3 = transient_gi3Reprojected_fetch(texelPos);
                    packedData3.rgb = specResult.rgb;
                    packedData3 = clamp(packedData3, 0.0, FP16_MAX);
                    history_gi3_store(texelPos, packedData3);
                    #endif
                }
            }

            #if GI_DENOISE_PASS == 2
            history_gi5_store(texelPos, historyData5);
            #endif

            return;
        }
    }

    #if GI_DENOISE_PASS == 2
    history_geomViewNormal_store(texelPos, vec4(0.0));
    history_viewNormal_store(texelPos, vec4(0.0));
    #endif
}
