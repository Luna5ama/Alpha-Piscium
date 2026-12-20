#ifndef INCLUDE_techniques_gi_HybridTrace_glsl
#define INCLUDE_techniques_gi_HybridTrace_glsl a

#include "/util/GBufferData.glsl"
#include "/techniques/voxel/VoxelTraversal.glsl"

const float GI_SCREEN_NEAR_DISTANCE = 4.0;
const float GI_RAY_END = 1e20;
const int GI_SCREEN_CLEAR = 0;
const int GI_SCREEN_HIT = 1;
const int GI_SCREEN_EXHAUSTED = 2;
const int GI_SCREEN_UNCOVERED = 3;

// Clip t in original ray units against a half-space with signed distance a + bt.
bool gi_clipPlane(float a, float b, inout vec2 interval) {
    if (b == 0.0) return a >= 0.0;
    float t = -a / b;
    if (b > 0.0) interval.x = max(interval.x, t);
    else interval.y = min(interval.y, t);
    return interval.x < interval.y;
}

bool gi_gridInterval(vec3 worldPos, vec3 dir, inout vec2 interval) {
    vec3 p = worldPos - _voxel_gridOriginF;
    vec3 q = vec3(VOXEL_GRID_SIZE * VOXEL_BRICK_SIZE) - p;
    if ((dir.x == 0.0 && q.x <= 0.0) || (dir.y == 0.0 && q.y <= 0.0) || (dir.z == 0.0 && q.z <= 0.0)) return false;
    return gi_clipPlane(p.x, dir.x, interval) && gi_clipPlane(q.x, -dir.x, interval)
        && gi_clipPlane(p.y, dir.y, interval) && gi_clipPlane(q.y, -dir.y, interval)
        && gi_clipPlane(p.z, dir.z, interval) && gi_clipPlane(q.z, -dir.z, interval);
}

bool gi_screenInterval(vec3 p, vec3 d, inout vec2 interval) {
    vec4 a = global_camProj * vec4(p, 1.0);
    vec4 b = global_camProj * vec4(d, 0.0);
    a.xy += 2.0 * uval_taaJitterUV * a.w;
    b.xy += 2.0 * uval_taaJitterUV * b.w;
    return gi_clipPlane(-nearPlane - p.z, -d.z, interval)
        && gi_clipPlane(65536.0 + p.z, d.z, interval)
        && gi_clipPlane(a.w + a.x, b.w + b.x, interval)
        && gi_clipPlane(a.w - a.x, b.w - b.x, interval)
        && gi_clipPlane(a.w + a.y, b.w + b.y, interval)
        && gi_clipPlane(a.w - a.y, b.w - b.y, interval);
}

vec3 gi_rasterPos(vec3 p) {
    vec2 uv = coords_viewToScreen(p, global_camProj).xy + uval_taaJitterUV;
    return vec3(uv * uval_mainImageSize, near / -p.z);
}

vec3 gi_screenSurface(ivec2 pixel, float z) {
    vec2 uv = coords_texelToUV(pixel, uval_mainImageSizeRcp) - uval_taaJitterUV;
    return coords_toViewCoord(uv, z, global_camProjInverse);
}

// Hi-Z bounds select cells. The pixel's depth and geometric plane decide the hit.
int gi_traceScreen(vec3 p, vec3 d, vec2 segment, bool requireCoverage, bool insideGrid, float winningEnd,
                   out float hitT, out ivec2 hitPixel) {
    hitT = GI_RAY_END;
    hitPixel = ivec2(-1);
    if (segment.y <= segment.x) return GI_SCREEN_CLEAR;
    vec2 span = segment;
    bool covered = gi_screenInterval(p, d, span);
    if (requireCoverage && (!covered || any(notEqual(span, segment)))) return GI_SCREEN_UNCOVERED;
    if (!covered) return GI_SCREEN_CLEAR;

    vec3 a = gi_rasterPos(fma(d, vec3(span.x), p));
    vec3 delta = gi_rasterPos(fma(d, vec3(span.y), p)) - a;
    vec2 stepDir = sign(delta.xy);
    int level = 0;
    int maxLevel = min(findMSB(min(uval_mainImageSizeI.x, uval_mainImageSizeI.y)), 12);
    // The common ancestor bounds the solid depth of every cell the segment visits.
    // A disjoint ray grows one level per step and clears this node before its step limit.
    vec2 endXY = a.xy + delta.xy;
    vec2 firstXY = min(a.xy, endXY);
    vec2 lastXY = max(a.xy, endXY);
    if (all(greaterThanEqual(firstXY, vec2(1.0))) &&
        all(lessThan(lastXY, uval_mainImageSize - 1.0))) {
        // Keep a margin for the forward ULP step and separately rounded raster endpoints.
        vec2 pixelPad = max(vec2(0.001), 2.4e-7 * lastXY);
        ivec2 lo = ivec2(floor(firstXY - pixelPad));
        ivec2 hi = ivec2(floor(lastXY + pixelPad));
        ivec2 difference = lo ^ hi;
        int coverLevel = findMSB(uint(difference.x | difference.y)) + 1;
        if (coverLevel <= maxLevel) {
            ivec4 tile = global_hizTiles[coverLevel];
            ivec2 cell = lo >> coverLevel;
            if (all(lessThan(cell, tile.zw))) {
                vec2 bounds = texelFetch(usam_hiz, tile.xy + cell, 0).ba;
                bounds.x = abs(bounds.x);
                vec2 rayZ = vec2(a.z, a.z + delta.z);
                float pad = 1e-6 * max(1.0, max(abs(rayZ.x), abs(rayZ.y)));
                if (max(rayZ.x, rayZ.y) < bounds.y - pad || min(rayZ.x, rayZ.y) > bounds.x + pad) {
                    return GI_SCREEN_CLEAR;
                }
            }
        }
    }
    float maxU = 1.0;
    if (winningEnd < span.y && winningEnd >= span.x) {
        vec2 z = fma(vec2(winningEnd, span.y), vec2(d.z), vec2(p.z));
        float pixelLength = max(abs(delta.x), abs(delta.y));
        if (pixelLength > 4.0 && z.x < -nearPlane && z.y < -nearPlane) {
            // Perspective maps the ray fraction to projected distance by zEnd / zAtLimit.
            // Keep three extra pixels for the cell footprint and rounded raster endpoints.
            float fraction = (winningEnd - span.x) / (span.y - span.x);
            maxU = min(1.0, fraction * (z.y / z.x) + 3.0 / pixelLength + 1e-4);
        }
    }
    #ifdef VOXY
    // Only LOD geometry needs a screen test beyond the ordinary near overlap.
    // Cull whole cells past that point, then check the exact distance at the leaf.
    float nearU = 1.0;
    if (insideGrid && span.y > GI_SCREEN_NEAR_DISTANCE) {
        vec2 z = fma(vec2(GI_SCREEN_NEAR_DISTANCE, span.y), vec2(d.z), vec2(p.z));
        nearU = span.x > GI_SCREEN_NEAR_DISTANCE ? -1.0 :
            (GI_SCREEN_NEAR_DISTANCE - span.x) / (span.y - span.x) * (z.y / z.x) + 1e-4;
    }
    #endif
    float u = 0.0;
    for (int stepIndex = 0; stepIndex < 128; ++stepIndex) {
        vec2 xy = fma(delta.xy, vec2(u), a.xy);
        float size = float(1 << level);
        // A boundary belongs to the cell ahead in the direction of traversal.
        vec2 cellXY = mix(floor(xy / size), ceil(xy / size) - 1.0, lessThan(stepDir, vec2(0.0)));
        ivec4 tile = global_hizTiles[level];
        ivec2 cell = clamp(ivec2(cellXY), ivec2(0), tile.zw - 1);
        // Clamp texture reads at the viewport, but advance across the geometric cell boundary.
        vec2 edge = (cellXY + vec2(greaterThan(stepDir, vec2(0.0)))) * size;
        vec2 crossU = mix((edge - a.xy) / delta.xy, vec2(2.0), equal(stepDir, vec2(0.0)));
        float endU = min(1.0, min(crossU.x, crossU.y));
        vec2 depth = texelFetch(usam_hiz, tile.xy + cell, 0).ba;
        vec2 z = fma(vec2(u, endU), vec2(delta.z), vec2(a.z));
        bool overlap = max(z.x, z.y) >= depth.y && min(z.x, z.y) <= abs(depth.x);
        #ifdef VOXY
        bool lod = depth.x < 0.0;
        overlap = overlap && (u <= nearU || lod);
        #endif
        if (overlap && level > 0) {
            --level;
            continue;
        }
        if (overlap) {
            float viewZ = texelFetch(usam_gbufferSolidViewZ, cell, 0).r;
            bool originSurface = viewZ == p.z && p.z <= -nearPlane
                && all(equal(ivec2(floor(gi_rasterPos(p).xy)), cell));
            if (viewZ > -65536.0 && !originSurface) {
                GBufferData data = gbufferData_init();
                gbufferData1_unpack(texelFetch(usam_gbufferSolidData1, cell, 0), data);
                float cosTheta = dot(data.geomNormal, d);
                if (abs(cosTheta) > 1e-5) {
                    float t = dot(gi_screenSurface(cell, viewZ) - p, data.geomNormal) / cosTheta;
                    bool inRange = t > 0.0 && t >= span.x && t <= span.y;
                    #ifdef VOXY
                    inRange = inRange && (!insideGrid || lod || t <= GI_SCREEN_NEAR_DISTANCE);
                    #endif
                    if (inRange) {
                        vec2 raster = gi_rasterPos(fma(d, vec3(t), p)).xy;
                        if (all(equal(ivec2(floor(raster)), cell))) {
                            hitT = t;
                            hitPixel = cell;
                            return GI_SCREEN_HIT;
                        }
                    }
                }
            }
        }
        if (endU >= 1.0) return GI_SCREEN_CLEAR;
        // Step one projected-coordinate ULP past the boundary shared by adjacent cells.
        vec2 pixelUlp = max(abs(edge), vec2(1.0)) * 1.2e-7;
        vec2 du = pixelUlp / max(abs(delta.xy), vec2(1e-30));
        u = max(uintBitsToFloat(floatBitsToUint(u) + 1u), endU + (crossU.x <= crossU.y ? du.x : du.y));
        if (u >= maxU) return GI_SCREEN_CLEAR;
        level = min(level + 1, maxLevel);
    }
    return GI_SCREEN_EXHAUSTED;
}

int gi_traceScreen(vec3 p, vec3 d, vec2 segment, bool requireCoverage, out float hitT, out ivec2 hitPixel) {
    return gi_traceScreen(p, d, segment, requireCoverage, false, GI_RAY_END, hitT, hitPixel);
}

int gi_traceGridScreen(vec3 p, vec3 d, vec2 grid, float winningEnd, out float hitT, out ivec2 hitPixel) {
    #ifdef VOXY
    grid.y = min(grid.y, winningEnd);
    #else
    grid.y = min(grid.y, GI_SCREEN_NEAR_DISTANCE);
    #endif
    return gi_traceScreen(p, d, grid, false, true, winningEnd, hitT, hitPixel);
}

#endif
