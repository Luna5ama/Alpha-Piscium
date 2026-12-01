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

// A camera-origin ray has no receiver lightmap texel (receiverPixel.x < 0).
void gi_resolveRay(inout restir_InitialCandidate candidate, ivec2 receiverPixel, vec3 p, vec3 dir) {
    vec3 scenePos = coords_pos_viewToWorld(p, gbufferModelViewInverse);
    vec3 worldPos = scenePos + cameraPosition;
    vec3 d = candidate.rayDirView;
    vec2 grid = vec2(0.0, GI_RAY_END);
    bool hasGrid = gi_gridInterval(worldPos, dir, grid);
    float t;
    ivec2 hitPixel;
    int status = gi_traceScreen(p, d, vec2(0.0, hasGrid ? grid.x : GI_RAY_END), false, t, hitPixel);
    if (status == GI_SCREEN_CLEAR && hasGrid) {
        status = gi_traceScreen(p, d, vec2(grid.x, min(GI_SCREEN_NEAR_DISTANCE, grid.y)), false, t, hitPixel);
        const float selfOffset = 0.005;
        float bias = grid.x > 0.0 ? 0.0 : min(selfOffset, grid.y);
        VoxelRay ray = voxelray_setup(fma(dir, vec3(bias), worldPos), dir, 0u);
        VoxelHit hit = voxel_traceRay(ray, 256, true);
        float voxelT = hit.hit ? ray.lastT + bias : GI_RAY_END;
        if (status == GI_SCREEN_HIT) {
            vec3 screenWorld = fma(dir, vec3(t), worldPos);
            bool same = hit.hit && gi_sameVoxelSurface(hit, screenWorld, hitPixel);
            if (same || (t < voxelT && (!voxel_traceExhausted(hit, ray) || ray.lastT + bias > t))) {
                gi_shadeScreen(candidate, t, hitPixel, screenWorld, -dir, same ? hit.materialID : 0u, hit.hitPos);
                return;
            }
        }
        if (hit.hit) {
            if (dot(hit.normal, hit.normal) == 0.0) {
                // An opaque occupied start cell has no entering face.
                candidate.hitDistance = RESTIR_INITIAL_CANDIDATE_TRACE_EXHAUSTED;
                return;
            }
            gi_shadeVoxel(candidate, hit, voxelT, -dir, gi_voxelScreenPixel(hit, fma(d, vec3(voxelT), p)));
            return;
        }
        status = voxel_traceExhausted(hit, ray) ? GI_SCREEN_EXHAUSTED :
            gi_traceScreen(p, d, vec2(grid.y, GI_RAY_END), false, t, hitPixel);
    }
    if (status == GI_SCREEN_HIT) {
        gi_shadeScreen(candidate, t, hitPixel, fma(dir, vec3(t), worldPos), -dir, 0u, vec3(0.0));
    } else if (status == GI_SCREEN_CLEAR) {
        candidate.hitDistance = RESTIR_INITIAL_CANDIDATE_ENVIRONMENT;
        candidate.radiance = restir_initialSample_sanitizeRadiance(gi_environmentRadiance(receiverPixel, scenePos, dir));
    } else {
        candidate.hitDistance = RESTIR_INITIAL_CANDIDATE_TRACE_EXHAUSTED;
    }
}
