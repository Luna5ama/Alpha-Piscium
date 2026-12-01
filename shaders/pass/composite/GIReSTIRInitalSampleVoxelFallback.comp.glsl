#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#pragma optionNV(unroll none)

layout(local_size_x = 16, local_size_y = 16) in;

layout(rgba16f) uniform restrict image2D uimg_rgba16f;
layout(r32f) uniform restrict writeonly image2D uimg_r32f;
layout(r32ui) uniform restrict uimage2D uimg_r32ui;
layout(rg32ui) uniform restrict writeonly uimage2D uimg_rg32ui;
layout(rgba32ui) uniform restrict uimage2D uimg_rgba32ui;
layout(rgba8) uniform restrict writeonly image2D uimg_rgba8;

#define RESTIR_INITIAL_CANDIDATE_WRITE
#define RESTIR_INITIAL_RESULT_WRITE
#include "/techniques/gi/InitialSample.glsl"
#include "/techniques/gi/TemporalSplat.glsl"
#define VOXEL_TRACE_TRUST_MATERIAL_ID
#include "/techniques/voxel/VoxelTrace.glsl"
#include "/techniques/gi/HybridTrace.glsl"
#include "/util/GBufferData.glsl"
#include "/util/Morton.glsl"
#include "/util/ThreadGroupTiling.glsl"

const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);

#include "/techniques/gi/ResolveRay.glsl"

void main() {
    restir_temporalSplatInitShared();
    voxel_initShared();

    uvec2 swizzledWGPos;
    if (!threadGroupTiling_lookup(swizzledWGPos)) return;
    uvec2 workGroupOrigin = swizzledWGPos << 4u;
    uint threadIdx = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uvec2 mortonPos = morton_8bDecode(threadIdx);
    ivec2 texelPos = ivec2(workGroupOrigin + mortonPos);

    if (!all(lessThan(texelPos, uval_renderImageSizeI))) {
        return;
    }

    restir_temporalSplat(texelPos);

    if (transient_restir_initialCandidate_fetch(texelPos).w != RESTIR_INITIAL_CANDIDATE_NEEDS_VOXEL) {
        return;
    }
    uvec4 directionAndPdf = transient_restir_initialCandidateDirection_fetch(texelPos);
    restir_InitialCandidate candidate = restir_initialCandidate_makeVoxelFallback(
        nzpacking_unpackNormalOct32(directionAndPdf.x),
        uintBitsToFloat(directionAndPdf.y)
    );

    float viewZ = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).x;
    if (viewZ <= -65536.0 || candidate.pdf <= 0.0) {
        restir_initialCandidate_storeResult(texelPos, restir_initialCandidate_makeInvalid(candidate.rayDirView));
        return;
    }

    vec2 screenPos = coords_texelToUV(texelPos, uval_renderImageSizeRcp) - uval_taaJitterUV;
    vec3 rayOriginView = coords_toViewCoord(screenPos, viewZ, global_camProjInverse);
    vec3 rayOriginWorld = coords_pos_viewToWorld(rayOriginView, gbufferModelViewInverse) + cameraPosition;
    vec3 rayWorldDir = coords_dir_viewToWorld(candidate.rayDirView);

    gi_resolveRay(candidate, texelPos, rayOriginView, rayOriginWorld, rayWorldDir);
    if (candidate.hitDistance == RESTIR_INITIAL_CANDIDATE_ENVIRONMENT) {
        candidate.radiance = gi_environmentRadiance(texelPos, coords_pos_viewToWorld(rayOriginView, gbufferModelViewInverse), rayWorldDir);
        candidate.radiance = restir_initialSample_sanitizeRadiance(candidate.radiance);
    }
    restir_initialCandidate_storeResult(texelPos, candidate);
}
