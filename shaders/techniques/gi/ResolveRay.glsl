#ifndef INCLUDE_techniques_gi_ResolveRay_glsl
#define INCLUDE_techniques_gi_ResolveRay_glsl

#include "/techniques/gi/HybridSurface.glsl"

void gi_shadeVoxel(inout restir_InitialCandidate candidate, VoxelHit hit, float t,
                   vec3 V, ivec2 screenPixel) {
    candidate.hitDistance = t;
    candidate.hitNormalView = coords_dir_worldToView(hit.normal);
    voxel_SurfaceData surface = voxel_sampleVoxelSurface(hit, 0.0);
    if (!surface.valid) return;
    vec3 lighting;
    if (!gi_secondaryCached(V, hit.hitPos, hit.normal, hit.normal, hit.materialID,
                            surface.material, voxel_faceIndexFromNormal(hit.normal), lighting)) {
        lighting = gi_secondaryHistory(screenPixel, surface.material);
    }
    candidate.radiance = restir_initialSample_sanitizeRadiance(surface.material.emissive
        + gi_hitDirectLighting(surface.material, hit.hitPos, V, hit.normal, hit.normal)
        + lighting);
}

// Camera-origin rays have no receiver lightmap texel.
void gi_resolveRay(inout restir_InitialCandidate candidate, ivec2 receiverPixel, vec3 p, vec3 dir) {
    vec3 worldPos = coords_pos_viewToWorld(p, gbufferModelViewInverse) + cameraPosition;
    float t;
    ivec2 pixel;
    VoxelHit hit;
    int status = gi_traceSurface(p, candidate.rayDirView, worldPos, dir, ivec3(-1), 0xffffffffu, t, pixel, hit);
    if (status == GI_SCREEN_HIT) {
        gi_shadeScreen(candidate, t, pixel, fma(dir, vec3(t), worldPos), -dir, hit.materialID, hit.hitPos);
    } else if (status == GI_VOXEL_HIT) {
        gi_shadeVoxel(candidate, hit, t, -dir, pixel);
    } else if (status == GI_SCREEN_CLEAR) {
        float skyLight = receiverPixel.x >= 0 ? transient_lmCoord_fetch(receiverPixel).y : 0.0;
        candidate.hitDistance = RESTIR_INITIAL_CANDIDATE_ENVIRONMENT;
        candidate.radiance = restir_initialSample_sanitizeRadiance(gi_environmentRadiance(skyLight, dir));
    } else {
        candidate.hitDistance = RESTIR_INITIAL_CANDIDATE_TRACE_EXHAUSTED;
    }
}

#endif
