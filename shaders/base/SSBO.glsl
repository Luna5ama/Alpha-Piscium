#include "/base/SsboBindings.glsl"

#ifndef GLOBAL_DATA_MODIFIER
#define GLOBAL_DATA_MODIFIER restrict readonly buffer

#endif

struct AEData {
    vec4 lastScreenAvgLum;
    vec4 screenAvgLum;

    vec4 expValues;
    vec2 hsPercents;
    uint shadowCount;
    uint highlightCount;
    uint weightSum;

    #ifdef SETTING_DEBUG_AE
    uint lumHistogram[256];
    uint lumHistogramMaxBinCount;
    float finalAvgLum;
    #endif
};

struct CameraData {
    uint frustumPlaneCount;
    vec4 frustumPlanes[6];
};

layout(std430, binding = SSBO_BINDING_GLOBAL_DATA) GLOBAL_DATA_MODIFIER GlobalData {
    uvec4 global_dispatchSize1;
    uvec4 global_dispatchSize2;
    uvec4 global_dispatchSize3;
    uvec4 global_dispatchSize4;
    uvec4 global_dispatchSize5; // Radiance cache face updates
    uvec4 global_dispatchSize6; // Shadow map tiles with water, listed from WATER_TILE_LIST_BASE
    uvec4 global_dispatchSize7; // Full-screen caustics passes, empty without water
    mat4 gbufferPrevModelViewInverse;
    mat4 global_shadowRotationMatrix;
    mat4 global_shadowRotationMatrixInverse;
    mat4 global_taaJitterMat;
    mat4 global_camProj;
    mat4 global_camProjInverse;
    mat4 global_prevCamProj;
    mat4 global_prevCamProjInverse;
    mat4 global_shadowProj;
    mat4 global_shadowProjInverse;
    mat4 global_shadowProjNext;
    mat4 global_shadowProjNextInverse;
    mat4 global_shadowView;
    mat4 global_shadowViewInverse;
    mat4 global_sceneToShadowNDC;
    mat4 global_shadowViewToShadowNDC;
    mat4 global_shadowNDCToScene;
    vec3 global_prevCameraDelta;
    CameraData global_cameraData;
    vec2 global_mipmapSizes[16];
    vec2 global_mipmapSizesRcp[16];
    ivec4 global_mipmapTiles3[16];
    ivec2 global_mipmapSizesI[16];
    ivec2 global_mipmapSizePrefixesPadded[16];
    ivec2 global_mipmapSizePrefixes[16];
    ivec4 global_parallaxMipPackedData[15];
    ivec4 global_hizTiles[16];
    ivec4 global_mipmapTileCeil[16];
    ivec4 global_mipmapTileCeilPadded[16];
    ivec3 global_shadowAABBMinPrev;
    ivec3 global_shadowAABBMaxPrev;
    ivec3 global_shadowAABBMin;
    ivec3 global_shadowAABBMax;
    vec3 global_shadowAABBMinHistory;
    vec3 global_shadowAABBMaxHistory;
    ivec3 global_shadowAABBMinNew;
    ivec3 global_shadowAABBMaxNew;
    float global_focusDistance;
    int global_lastWorldTime;
    float global_historyResetFactor;
    vec4 global_motionFactor; // x: speed, y: speed diff, z: angle dot, w: speed factor
    vec4 global_taaResetFactor; // x: clamp strictness, y: clamp method, z: history reset, w: clamp mix
    float global_turbidity;
    AEData global_aeData;
    uint global_atomicCounters[16];
    uint global_restirVisibilityRayCount;

    uint rc_entryCounter;
    uint rc_allocationCounter;
    uint rc_keyMismatchCounter;
    uint rc_poolOverflowCounter;
    uint rc_cacheHitCounter;
    uint rc_cacheMissCounter;
    uint pg_selectedCounter;
    uint pg_splatCounter;
    uint pg_noSlotCounter;
    uint pg_neighborCounter;
    uint pg_skyCounter;
    uint rc_paddingCounters[6];

    // Entry zero is neutral. Each bucket retains one priority/RGB observation.
    vec4 voxel_tintHistory[6];
    uint voxel_tintSamples[6][8];
    int voxel_tintLastFrame;
};

layout(std430, binding = SSBO_BINDING_INDIRECT_COMPUTE_DATA) GLOBAL_DATA_MODIFIER IndirectComputeData {
    uint indirectComputeData[];
};

// ShadowSampleSetup owns the entries below until the last shadow pass has run.
const uint WATER_TILE_LIST_BASE = 1024u;
