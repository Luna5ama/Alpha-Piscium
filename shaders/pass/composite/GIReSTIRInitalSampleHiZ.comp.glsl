#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#pragma optionNV(unroll none)

layout(local_size_x = 16, local_size_y = 16) in;

layout(rgba16f) uniform restrict image2D uimg_rgba16f;
layout(r32f) uniform restrict writeonly image2D uimg_r32f;
layout(r32ui) uniform restrict writeonly uimage2D uimg_r32ui;
layout(rg32ui) uniform restrict writeonly uimage2D uimg_rg32ui;
layout(rgb10_a2) uniform restrict writeonly image2D uimg_rgb10_a2;
layout(rgba8) uniform restrict writeonly image2D uimg_rgba8;
layout(rgba32ui) uniform restrict writeonly uimage2D uimg_rgba32ui;

const vec2 workGroupsRender = vec2(1.0, 1.0);

#define RESTIR_INITIAL_CANDIDATE_WRITE
#define RESTIR_INITIAL_DIRECTION_WRITE
#include "/techniques/HiZCheck.glsl"
#include "/techniques/gi/InitialSample.glsl"
#include "/techniques/gi/ResampleMaterial.glsl"
#include "/util/GBufferData.glsl"
#include "/util/Material.glsl"
#include "/util/Morton.glsl"
#include "/util/ThreadGroupTiling.glsl"

#define VOXEL_TRACE_TRUST_MATERIAL_ID
#include "/techniques/voxel/VoxelTrace.glsl"
#include "/techniques/gi/HybridTrace.glsl"

// C20 owns these two existing transient tiles before C21 writes the final
// candidate and spatial reuse stores the selected reconnection Jacobian.
void gi_storeInitialVoxel(ivec2 texel, vec3 originView, vec3 directionView) {
    // Use the same quantized direction the next dispatch will load.
    vec3 d = nzpacking_unpackNormalOct32(nzpacking_packNormalOct32(directionView));
    vec3 dir = coords_dir_viewToWorld(d);
    vec3 worldPos = coords_pos_viewToWorld(originView, gbufferModelViewInverse) + cameraPosition;
    vec2 grid = vec2(0.0, GI_RAY_END);
    if (!gi_gridInterval(worldPos, dir, grid)) {
        // No payload is read for a ray that never enters the voxel grid.
        return;
    }
    float bias = restir_initialVoxelBias(grid);
    VoxelRay ray = voxelray_setup(fma(dir, vec3(bias), worldPos), dir, 0u);
    VoxelHit hit = voxel_traceRay(ray, 256, true);
    uint state = hit.hit ? (hit.materialID | RESTIR_VOXEL_HIT_BIT)
        : (voxel_traceExhausted(hit, ray) ? RESTIR_VOXEL_EXHAUSTED : 0u);
    transient_restir_initialCandidateNormal_store(texel, uvec4(state));
    transient_restir_spatialInput_store(texel, floatBitsToUint(vec4(hit.normal, ray.lastT)));
}

void main() {
    voxel_initShared();
    uint workGroupIdx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uvec2 swizzledWGPos = ssbo_threadGroupTiling[workGroupIdx];
    uvec2 workGroupOrigin = swizzledWGPos << 4u;
    uint threadIdx = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uvec2 mortonPos = morton_8bDecode(threadIdx);
    ivec2 texelPos = ivec2(workGroupOrigin + mortonPos);

    restir_InitialCandidate candidate = restir_initialCandidate_init();

    if (all(lessThan(texelPos, uval_mainImageSizeI))) {
        transient_restir_primary_store(texelPos, uvec4(0u));

        float viewZ = hiz_groupGroundCheckSubgroupLoadViewZ(swizzledWGPos, 4, texelPos);

        if (viewZ > -65536.0) {
            vec2 screenPos = coords_texelToUV(texelPos, uval_mainImageSizeRcp) - uval_taaJitterUV;
            vec3 viewPos = coords_toViewCoord(screenPos, viewZ, global_camProjInverse);

            GBufferData gData = gbufferData_init();
            gbufferData1_unpack(texelFetch(usam_gbufferSolidData1, texelPos, 0), gData);
            gbufferData2_unpack(texelFetch(usam_gbufferSolidData2, texelPos, 0), gData);
            Material material = material_decode(gData);

            transient_restir_resampleMaterial_store(texelPos, resampleMaterial_pack(resampleMaterial_fromMaterial(material)));
            transient_solidAlbedo_store(texelPos, vec4(gData.albedo, gData.pbrSpecular.a));
            transient_geomViewNormal_store(texelPos, vec4(gData.geomNormal * 0.5 + 0.5, 0.0));
            transient_viewNormal_store(texelPos, vec4(gData.normal * 0.5 + 0.5, 0.0));

            vec3 V = normalize(-viewPos);
            PathGuide guide = pathGuide_none();
            #ifdef PATH_GUIDING_ENABLED
            #if SETTING_DEBUG_PATH_GUIDE >= 1 && SETTING_DEBUG_PATH_GUIDE <= 4
            guide = pathGuide_debugLobe();
            #else
            uint guideSlot = pathGuide_faceSlot(viewPos, gData.geomNormal);
            if (guideSlot != RC_INVALID) {
                guide = pathGuide_load(guideSlot);
            }
            #endif
            #endif
            float rayPdf = 0.0;
            vec3 rayDirView = restir_initialSample_generateRayDir(texelPos, gData.geomNormal, V, material, guide, rayPdf);
            candidate = restir_initialCandidate_makeInvalid(rayDirView);

            if (rayPdf > 0.0) {
                candidate = restir_initialCandidate_makeVoxelFallback(rayDirView, rayPdf);
                gi_storeInitialVoxel(texelPos, viewPos, rayDirView);
            }
        } else {
            transient_geomViewNormal_store(texelPos, vec4(0.0));
            transient_viewNormal_store(texelPos, vec4(0.0));
            transient_restir_resampleMaterial_store(texelPos, vec4(0.0));
            transient_solidAlbedo_store(texelPos, vec4(0.0));
        }

        restir_initialCandidate_store(texelPos, candidate);
    }
}
