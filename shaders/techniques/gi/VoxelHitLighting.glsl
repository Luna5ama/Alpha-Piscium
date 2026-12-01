#ifndef INCLUDE_techniques_gi_VoxelHitLighting_glsl
#define INCLUDE_techniques_gi_VoxelHitLighting_glsl
#include "/techniques/gi/HitDirectLighting.glsl"
#include "/techniques/gi/RadianceCacheSample.glsl"

bool gi_voxelCacheLight(vec3 V, vec3 worldPos, vec3 N, vec3 geomN, uint voxelMaterialID,
                        Material material, uint tracedFace, out vec3 indirect) {
    indirect = vec3(0.0);
    #ifdef SETTING_RC_ENABLE
    if (voxelMaterialID != 0u) {
        uint level = rc_selectLevel(worldPos);
        vec3 face = rc_faceNormal(rc_dominantFaceId(geomN));
        vec3 ownerPos = worldPos - face * ldexp(1e-3, int(level));
        if (voxel_getMaterialID(ivec3(floor(ownerPos))) == voxelMaterialID) {
            RCLookupResult rc = rc_lookupDiffuseGI(V, worldPos, N, geomN, voxelMaterialID, tracedFace, material);
            if (rc.weight > 0.0 && all(lessThanEqual(abs(rc.radiance), vec3(FLT_MAX)))) {
                indirect = rc.radiance;
                return true;
            }
        }
    }
    #endif
    return false;
}

#endif
