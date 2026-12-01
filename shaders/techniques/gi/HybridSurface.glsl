#ifndef INCLUDE_techniques_gi_HybridSurface_glsl
#define INCLUDE_techniques_gi_HybridSurface_glsl

#include "/techniques/voxel/VoxelTrace.glsl"
#include "/techniques/gi/HybridTrace.glsl"

const int GI_VOXEL_HIT = 4;

bool gi_sameVoxelSurface(VoxelHit hit, vec3 screenWorld, ivec2 pixel) {
    GBufferData data = gbufferData_init();
    gbufferData1_unpack_world(texelFetch(usam_gbufferSolidData1, pixel, 0), data);
    vec3 ownerOffset = hit.normal * 0.001;
    return data.materialID == hit.materialID && dot(data.geomNormal, hit.normal) > 0.98
        && distance(screenWorld, hit.hitPos) <= 0.015
        && all(equal(floor(screenWorld - ownerOffset), floor(hit.hitPos - ownerOffset)));
}

ivec2 gi_voxelScreenPixel(VoxelHit hit, vec3 hitView) {
    if (hitView.z >= -nearPlane) return ivec2(-1);
    ivec2 pixel = ivec2(floor(gi_rasterPos(hitView).xy));
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, uval_renderImageSizeI))) return ivec2(-1);
    float z = texelFetch(usam_gbufferSolidViewZ, pixel, 0).r;
    if (z <= -65536.0) return ivec2(-1);
    vec3 center = gi_screenSurface(pixel, z);
    vec3 N = coords_dir_worldToView(hit.normal);
    // Lift the depth sample's plane to the projected hit's exact subpixel.
    float denom = dot(hitView, N);
    if (abs(denom) < 1e-5) return ivec2(-1);
    vec3 delta = hitView * (dot(center - hitView, N) / denom);
    return gi_sameVoxelSurface(hit, hit.hitPos + mat3(gbufferModelViewInverse) * delta, pixel) ? pixel : ivec2(-1);
}

// All distances are measured along the same unit ray from p, including the voxel bias.
int gi_traceSurface(vec3 p, vec3 d, vec3 worldPos, vec3 dir, ivec3 emittingCell, uint emittingMaterial,
                    out float t, out ivec2 pixel, out VoxelHit hit) {
    hit.hit = false;
    hit.materialID = 0u;
    hit.hitPos = vec3(0.0);
    hit.normal = vec3(0.0);
    vec2 grid = vec2(0.0, GI_RAY_END);
    bool hasGrid = gi_gridInterval(worldPos, dir, grid);
    int status = gi_traceScreen(p, d, vec2(0.0, hasGrid ? grid.x : GI_RAY_END), false, t, pixel);
    if (status != GI_SCREEN_CLEAR || !hasGrid) return status;

    float bias = grid.x > 0.0 ? 0.0 : min(0.005, grid.y);
    VoxelRay ray = voxelray_setup(fma(dir, vec3(bias), worldPos), dir, 0u);
    hit = voxel_traceRay(ray, 256, true, emittingCell, emittingMaterial);
    float voxelT = hit.hit ? ray.lastT + bias : GI_RAY_END;
    bool exhausted = voxel_traceExhausted(hit, ray);
    float nearEnd = min(GI_SCREEN_NEAR_DISTANCE, grid.y);
    // Include the shared-surface tolerance and world-position rounding in the screen bound.
    float worldScale = max(abs(worldPos.x), max(abs(worldPos.y), abs(worldPos.z)));
    float winningEnd = min(nearEnd, voxelT + 0.0625 + worldScale * 4.8e-7);
    status = gi_traceScreen(p, d, vec2(grid.x, nearEnd), false, winningEnd, t, pixel);
    if (status == GI_SCREEN_EXHAUSTED) return status;
    if (status == GI_SCREEN_HIT) {
        if (hit.hit && gi_sameVoxelSurface(hit, fma(dir, vec3(t), worldPos), pixel)) return status;
        if (t < voxelT && (!exhausted || t < ray.lastT + bias)) {
            hit.materialID = 0u;
            return status;
        }
    }
    if (hit.hit) {
        if (dot(hit.normal, hit.normal) == 0.0) return GI_SCREEN_EXHAUSTED;
        t = voxelT;
        pixel = gi_voxelScreenPixel(hit, fma(d, vec3(t), p));
        return GI_VOXEL_HIT;
    }
    return exhausted ? GI_SCREEN_EXHAUSTED :
        gi_traceScreen(p, d, vec2(grid.y, GI_RAY_END), false, t, pixel);
}
#endif
