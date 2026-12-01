// VoxelTrace.glsl
// Hierarchical DDA ray-tracer for the dense 64-tree voxel representation.
//
// Tree structure (see Voxelization.glsl):
//   4-5 levels depending on VOXEL_GRID_SIZE, from a single root node down
//   to individual blocks.  Each node is a 64-bit mask (uvec2) whose bits
//   indicate which of the 4^3 = 64 children are non-empty.
//
//   Level 1 (leaf) : bit = individual block in a 4^3 sub-region
//   Level 2        : bit = 4^3 sub-region within a 16^3 brick
//   Level 3+       : bit = aggregate of children at the level below
//   Level TOP      : single root covering the full grid
//
// Algorithm:
//   Hierarchical descent / ascent through the tree.  The ray starts at the
//   top level and descends into non-empty children.  When a child is empty
//   the DDA skips to the exit of that child's cell, then ascends to the
//   correct parent level. At the leaf level (L1), the material selects the
//   full-cube fast path or generated block-model intersection.
//
// Entry points:
//   voxelray_setup(origin, dir, callbackData) → VoxelRay
//     Clips ray to grid, computes initial state.  Requires voxel_initShared().
//     Returns ray.level == 0 if ray misses the grid entirely.
//
//   voxel_traceRay(inout VoxelRay ray, int maxSteps) → VoxelHit
//     Traces up to maxSteps iterations.  On exhaustion the ray state is
//     written back for resumption (ray.level > 0).  On hit or grid exit
//     ray.level is set to 0.
//
//   voxel_traceExhausted(hit, ray) → bool
//     True when the step budget ran out before a hit or grid exit.
//
// Must be included AFTER /Base.glsl (provides cameraPositionInt/Fract).
// The VOXEL_*_DATA_MODIFIER defines must be set before including this file.

#ifndef INCLUDE_techniques_VoxelTrace_glsl
#define INCLUDE_techniques_VoxelTrace_glsl a

#include "/techniques/voxel/VoxelRayState.glsl"
#include "/techniques/voxel/VoxelHit.glsl"
#include "/techniques/voxel/VoxelAlphaTest.glsl"
#include "/techniques/voxel/VoxelTraversal.glsl"

// ---------------------------------------------------------------------------
// voxelray_setup
// Clips the ray to the voxel grid AABB, advances to the entry point, and
// initialises all VoxelRay fields ready for voxel_traceRay.
// Requires voxel_initShared() to have been called first (uses _voxel_spreadLUT).
// Returns a ray with level == 0 if the ray misses the grid entirely.
// ---------------------------------------------------------------------------
VoxelRay voxelray_setup(vec3 worldRayOrigin, vec3 worldRayDir, uint callbackData) {
    VoxelRay ray = voxelray_init();
    ray.worldRayOrigin = worldRayOrigin;
    ray.callbackData = callbackData;

    const int GRID_BLOCKS = VOXEL_GRID_SIZE * VOXEL_BRICK_SIZE;
    const float EPS = 1e-4;

    // Sanitize direction — avoid zero components
    worldRayDir = mix(worldRayDir, vec3(1e-7), lessThan(abs(worldRayDir), vec3(1e-7)));
    ray.worldRayDir = worldRayDir;

    vec3 gridOriginF = _voxel_gridOriginF;
    vec3 posGrid = worldRayOrigin - gridOriginF;

    vec3 invDir = 1.0 / worldRayDir;
    vec3 tOrig = -posGrid * invDir;
    vec3 t1g = fma(vec3(float(GRID_BLOCKS)), invDir, tOrig);
    vec3 tMinG = min(tOrig, t1g);
    vec3 tMaxG = max(tOrig, t1g);
    float tEnter = max(max(tMinG.x, tMinG.y), tMinG.z);
    float tExitG = min(min(tMaxG.x, tMaxG.y), tMaxG.z);

    if (tEnter > tExitG || tExitG <= 0.0) {
        // Miss — level stays 0
        return ray;
    }

    float tCurrent = max(tEnter, 0.0) + EPS;
    vec3 startPos = fma(worldRayDir, vec3(tCurrent), posGrid);
    startPos = clamp(startPos, vec3(EPS), vec3(float(GRID_BLOCKS) - EPS));
    ivec3 blockPos = ivec3(floor(startPos));

    ray.lastT = tCurrent;

    // Entry axis (only meaningful when ray started outside the grid)
    ray.lastAxis = -1;
    if (tEnter > 0.0) {
        ray.lastAxis = (tMinG.x >= tMinG.y && tMinG.x >= tMinG.z) ? 0 : (tMinG.y >= tMinG.z ? 1 : 2);
    }

    // Encode initial block position as fullMorton via shared spread LUT
    ray.fullMorton = _voxel_packBlockPos(blockPos);
    ray.level = 1;

    return ray;
}

// ---------------------------------------------------------------------------
// Primary trace function (stateful)
// ---------------------------------------------------------------------------
VoxelHit voxel_traceRay(inout VoxelRay ray, int maxSteps, bool reuseDirectionSign, ivec3 emittingCell, uint emittingMaterial) {
    #if VOXEL_TRACE_DEBUG_COUNTERS
    ivec4 debugCounters = ivec4(0);
    #endif

    // Early-out: ray missed grid or is already complete
    if (ray.level != 0) {
        const int GRID_BLOCKS = VOXEL_GRID_SIZE * VOXEL_BRICK_SIZE;

        vec3 worldRayOrigin = ray.worldRayOrigin;
        vec3 worldRayDir = ray.worldRayDir;

        // ---- Coordinate frame: grid-local block space [0, GRID_BLOCKS) ----
        vec3 gridOriginF = _voxel_gridOriginF;
        vec3 posGrid = worldRayOrigin - gridOriginF;

        vec3 invDir = 1.0 / worldRayDir;

        // ---- Precompute DDA stepping ----
        ivec3 directionSign = floatBitsToInt(worldRayDir) >> 31;
        ivec3 boundOffsetMask = ~directionSign;
        vec3 tOrig = -posGrid * invDir;
        ivec3 stepDir = reuseDirectionSign ? (boundOffsetMask & 2) - 1 : ivec3(sign(worldRayDir));
        ivec3 stepBack = reuseDirectionSign ? directionSign : min(stepDir, ivec3(0));

        // ---- Seed DDA state from ray ----
        float lastT = ray.lastT;
        int lastAxis = ray.lastAxis;
        int level = ray.level;
        uint fullMorton = ray.fullMorton;

        // Derive blockPos from the authoritative fullMorton (avoids clamp/bias ambiguity)
        ivec3 blockPos = ivec3(morton3D_30bDecode(fullMorton));

        #ifdef RESTIR_INITIAL_CANDIDATE_WRITE
        int steps = 0;
        bool advance = false;
        bool atLeaf = false;
        bool nextXChildEmpty = false;
        while (level != 0) {
            if (atLeaf) {
        #else
        for (int i = 0; i < maxSteps; i++) {
            #if VOXEL_TRACE_DEBUG_COUNTERS
            debugCounters.x++;
            #endif

            // Load node mask at current level
            uint childShift = 6u * uint(level - 1);
            uint mortonPrefix = fullMorton >> childShift;

            // Branchless bit check
            uint childBit = 1u << (mortonPrefix & 31u);
            uint maskPart = voxel_treeScalar[_voxel_levelOffsets[level] + (mortonPrefix >> 5u)];
            bool isHit = (maskPart & childBit) != 0u;

            #ifdef INCLUDE_techniques_gi_PairwiseMISMetadata_glsl
            if (isHit && level != 1) {
                level--;
                #if VOXEL_TRACE_DEBUG_COUNTERS
                debugCounters.y++;
                #endif
                continue;
            }

            if (isHit) {
            #else
            if (isHit && level == 1) {
            #endif
        #endif
                uint allocID = voxel_brickAllocID[fullMorton >> 12u];
                uint materialData = voxel_materials[(allocID << 12u) + (fullMorton & 0xFFFu)];
                uint material = voxel_decodeMaterialID(materialData);
                bool isFullCube = bool(materialData & 1u);

                bool traceMaterial = voxel_hasSurfaceMaterial(material) && (material != emittingMaterial || any(notEqual(blockPos, emittingCell)));
                if (isFullCube && traceMaterial) {
                    float cubeT = lastT;
                    vec3 cubeNormal = -vec3(stepDir) * vec3(equal(ivec3(lastAxis), ivec3(0, 1, 2)));
                    if (voxel_alphaTestThreshold(material, voxel_faceIndexFromNormal(cubeNormal)) == 0.0 ||
                        voxel_intersectAlphaTestedCube(material, posGrid - vec3(blockPos),
                            worldRayDir, invDir, uintBitsToFloat(0x7F800000u), cubeT, cubeNormal)) {
                        VoxelHit result;
                        result.hit = true;
                        result.hitPos = fma(worldRayDir, vec3(cubeT), worldRayOrigin);
                        ray.lastT = cubeT;
                        result.materialID = material;
                        result.normal = cubeNormal;
                        ray.level = 0;
                        #if VOXEL_TRACE_DEBUG_COUNTERS
                        result.debugCounters = debugCounters;
                        #endif
                        return result;
                    }
                } else if (!emittingSurface) {
                    #ifndef VOXEL_TRACE_TRUST_MATERIAL_ID
                    bool isKnown = material < textureSize(usam_pbrLUT0, 0).x &&
                        material < textureSize(usam_pbrLUT1, 0).x &&
                        material < textureSize(usam_pbrLUT2, 0).y;
                    uint lookupMaterial = isKnown ? material : 0u;
                    #else
                    uint lookupMaterial = material;
                    #endif

                    uint blockModelMetadata = voxel_directionalModel(lookupMaterial, directionSign);
                    if (blockModelMetadata != 0u && material != MATERIAL_ID_WATER) {
                        vec3 blockLocalRayOrigin = posGrid - vec3(blockPos);
                        float modelT;
                        vec3 modelNormal;
                        if (voxel_intersectAlphaTestedBlockModel(
                                blockModelMetadata, material, blockLocalRayOrigin,
                                worldRayDir, invDir, uintBitsToFloat(0x7F800000u), false, modelT, modelNormal)) {
                            VoxelHit result;
                            result.hit = true;
                            result.hitPos = fma(worldRayDir, vec3(modelT), worldRayOrigin);
                            ray.lastT = modelT;
                            result.materialID = material;
                            result.normal = modelNormal;
                            ray.level = 0;
                            #if VOXEL_TRACE_DEBUG_COUNTERS
                            result.debugCounters = debugCounters;
                            #endif
                            return result;
                        }
                    }
                }

                #ifndef RESTIR_INITIAL_CANDIDATE_WRITE
                isHit = false;
                #endif
        #ifdef RESTIR_INITIAL_CANDIDATE_WRITE
            }
        #else
            #ifdef INCLUDE_techniques_gi_PairwiseMISMetadata_glsl
                }
            #else
                }
            #endif
        #endif

            #ifdef RESTIR_INITIAL_CANDIDATE_WRITE
            // Periodically regroup lanes so early arrivals can intersect
            // their materials without waiting for the longest march in the subgroup.
            atLeaf = false;
            bool exhausted = false;
            for (int phaseStep = 0; phaseStep < 16; ++phaseStep) {
                if (advance) {
            #elif !defined(INCLUDE_techniques_gi_PairwiseMISMetadata_glsl)
                {
                    if (isHit) {
                        level--;
                        #if VOXEL_TRACE_DEBUG_COUNTERS
                        debugCounters.y++;
                        #endif
                    } else {
            #else
                {
                {
            #endif
                // ---- Empty child — skip to exit of child cell ----
                #if VOXEL_TRACE_DEBUG_COUNTERS
                if (level == 1) debugCounters.w++;
                else debugCounters.z++;
                #endif

                ivec2 sizeMask = _voxel_levelSizeMask[level];
                ivec3 cellMin = blockPos & sizeMask.x;
                ivec3 target = cellMin + (sizeMask.y & boundOffsetMask);

                vec3 tExit = fma(vec3(target), invDir, tOrig);
                #ifdef RESTIR_INITIAL_CANDIDATE_WRITE
                // A lone X crossing stays in this node when its forward Morton sibling is empty.
                // Charge the skipped child and keep its exit planes for the normal DDA update.
                if (nextXChildEmpty && steps < maxSteps && tExit.x < min(tExit.y, tExit.z)) {
                    int delta = stepDir.x * sizeMask.y;
                    cellMin.x += delta;
                    target.x += delta;
                    tExit.x = fma(float(target.x), invDir.x, tOrig.x);
                    ++steps;
                    #if VOXEL_TRACE_DEBUG_COUNTERS
                    ++debugCounters.x;
                    if (level == 1) ++debugCounters.w;
                    else ++debugCounters.z;
                    #endif
                }
                #endif
                lastT = min(min(tExit.x, tExit.y), tExit.z);

                // Reuse lastT to identify exit axis (saves 3 MIN vs step+min)
                bvec3 nonExitMask = greaterThan(tExit, vec3(lastT));

                ivec3 cellMax = cellMin + sizeMask.y - 1;
                ivec3 exitBlockPos = target + stepBack;
                #ifdef INCLUDE_techniques_gi_PairwiseMISMetadata_glsl
                ivec3 tracedBlockPos = clamp(
                    ivec3(floor(fma(worldRayDir, vec3(lastT), posGrid))), cellMin, cellMax
                );
                blockPos = mix(exitBlockPos, tracedBlockPos, nonExitMask);
                lastAxis = !nonExitMask.x ? 0 : (!nonExitMask.y ? 1 : 2);
                #else
                blockPos = exitBlockPos;
                if (nonExitMask.z) {
                    blockPos.z = clamp(int(floor(fma(worldRayDir.z, lastT, posGrid.z))), cellMin.z, cellMax.z);
                } else {
                    lastAxis = 2;
                }
                if (nonExitMask.y) {
                    blockPos.y = clamp(int(floor(fma(worldRayDir.y, lastT, posGrid.y))), cellMin.y, cellMax.y);
                } else {
                    lastAxis = 1;
                }
                if (nonExitMask.x) {
                    blockPos.x = clamp(int(floor(fma(worldRayDir.x, lastT, posGrid.x))), cellMin.x, cellMax.x);
                } else {
                    lastAxis = 0;
                }
                #endif

                if (uint(blockPos.x | blockPos.y | blockPos.z) >= uint(GRID_BLOCKS)) {
                    level = 0;
                    break;
                }

                uint oldFullMorton = fullMorton;
                fullMorton = _voxel_packBlockPos(blockPos);

                // Ascend: O(1) level recomputation via findMSB
                uint mortonDiff = oldFullMorton ^ fullMorton;
                int newLevel = ((findMSB(mortonDiff) * 43) >> 8) + 1;
                level = newLevel;
            #ifdef RESTIR_INITIAL_CANDIDATE_WRITE
                }
                if (steps >= maxSteps) {
                    exhausted = true;
                    break;
                }
                ++steps;
                #if VOXEL_TRACE_DEBUG_COUNTERS
                debugCounters.x++;
                #endif
                uint prefix = fullMorton >> (6u * uint(level - 1));
                uint word = voxel_treeScalar[_voxel_levelOffsets[level] + (prefix >> 5u)];
                bool occupied = (word & (1u << (prefix & 31u))) != 0u;
                nextXChildEmpty = ((prefix ^ uint(directionSign.x)) & 1u) == 0u &&
                    (word & (1u << ((prefix ^ 1u) & 31u))) == 0u;
                advance = !occupied || level == 1;
                if (occupied) {
                    if (level == 1) {
                        atLeaf = true;
                        break;
                    }
                    --level;
                    #if VOXEL_TRACE_DEBUG_COUNTERS
                    debugCounters.y++;
                    #endif
                }
            }
            if (exhausted || level == 0) break;
        }
        #else
            }
            }
        }
        #endif

        // Write back state for resumption if still active (not done)
        ray.level = level;
        if (level != 0) {
            ray.lastT = lastT;
            ray.lastAxis = (lastAxis >= 0 && lastAxis <= 2) ? lastAxis : 2;
            ray.fullMorton = fullMorton;
        }
    }

    VoxelHit result;
    result.hit = false;
    result.materialID = 0u;
    result.hitPos = vec3(0.0);
    result.normal = vec3(0.0, 1.0, 0.0);
    #if VOXEL_TRACE_DEBUG_COUNTERS
    result.debugCounters = debugCounters;
    #endif
    return result;
}

VoxelHit voxel_traceRay(inout VoxelRay ray, int maxSteps, bool reuseDirectionSign) {
    return voxel_traceRay(ray, maxSteps, reuseDirectionSign, ivec3(-1), 0xffffffffu);
}

VoxelHit voxel_traceRay(inout VoxelRay ray, int maxSteps) {
    return voxel_traceRay(ray, maxSteps, false);
}

// A trace that neither hit nor left the grid ran out of steps: what lies beyond is unknown, not sky.
bool voxel_traceExhausted(VoxelHit hit, VoxelRay ray) {
    return !hit.hit && ray.level != 0;
}

#endif // INCLUDE_techniques_VoxelTrace_glsl
