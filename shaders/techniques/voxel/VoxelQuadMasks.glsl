#ifndef INCLUDE_techniques_voxel_VoxelQuadMasks_glsl
#define INCLUDE_techniques_voxel_VoxelQuadMasks_glsl a

// Each row covers 32 ordered quads, starting every 16 quads in the model texture.
// Each axis has one column per closed interval of eight bins, in triangular order.
const int VOXEL_QUADS_PER_ROW = 2048;
const int VOXEL_QUAD_GROUP = 16;
const int VOXEL_QUAD_BINS = 8;
const int VOXEL_QUAD_INTERVALS = VOXEL_QUAD_BINS * (VOXEL_QUAD_BINS + 1) / 2;

#ifdef RESTIR_INITIAL_CANDIDATE_WRITE
uniform usampler2D usam_voxelQuadMasks;

uint voxel_quadMask(ivec2 firstQuad, vec3 rayOrigin, vec3 rayDir, float minT, float maxT) {
    vec3 start = fma(rayDir, vec3(minT), rayOrigin);
    vec3 end = fma(rayDir, vec3(maxT), rayOrigin);
    // Include model-space rounding at both ends, even far from the ray origin.
    vec3 magnitude = abs(rayOrigin);
    float pad = 1e-4 + 4e-6 * max(max(magnitude.x, magnitude.y), magnitude.z);
    ivec3 lo = ivec3(clamp((min(start, end) - pad) * float(VOXEL_QUAD_BINS), 0.0, float(VOXEL_QUAD_BINS - 1)));
    ivec3 hi = ivec3(clamp((max(start, end) + pad) * float(VOXEL_QUAD_BINS), 0.0, float(VOXEL_QUAD_BINS - 1)));
    ivec3 column = ((hi * (hi + 1)) >> 1) + lo + ivec3(0, 1, 2) * VOXEL_QUAD_INTERVALS;
    int first = firstQuad.y * VOXEL_QUADS_PER_ROW + (firstQuad.x >> 1);
    int row = first / VOXEL_QUAD_GROUP;
    uint bits = texelFetch(usam_voxelQuadMasks, ivec2(column.x, row), 0).x
              & texelFetch(usam_voxelQuadMasks, ivec2(column.y, row), 0).x
              & texelFetch(usam_voxelQuadMasks, ivec2(column.z, row), 0).x;
    // Clipping the model boxes can start a range partway through a row.
    // Shift in ones so every quad beyond the row still gets an exact test.
    return ~(~bits >> uint(first % VOXEL_QUAD_GROUP));
}
#endif

#endif
