#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#define GLOBAL_DATA_MODIFIER buffer
#define VOXEL_TRACE_TRUST_MATERIAL_ID
layout(local_size_x = 64) in;
#include "/techniques/gi/InitialSample.glsl"
#include "/techniques/voxel/VoxelTrace.glsl"
#include "/techniques/gi/HybridTrace.glsl"
#include "/techniques/gi/ResolveRay.glsl"
#include "/techniques/HandSH.glsl"

// Iris reads literal dispatch dimensions from the active branch.
#if SETTING_HAND_SH_RAYS == 1024
const ivec3 workGroups = ivec3(16, 1, 1);
#elif SETTING_HAND_SH_RAYS == 512
const ivec3 workGroups = ivec3(8, 1, 1);
#elif SETTING_HAND_SH_RAYS == 256
const ivec3 workGroups = ivec3(4, 1, 1);
#else
const ivec3 workGroups = ivec3(1, 1, 1);
#endif
shared vec3 directions[64];
shared vec3 radiances[64];
shared float cumulative[64];
shared uint sampledBin[64];
shared float intensity[64];
void main() {
    voxel_initShared();
    uint lane = gl_LocalInvocationIndex;
    cumulative[lane] = handGuide[lane].y;
    barrier();
    uint rayIndex = gl_GlobalInvocationID.x;
    vec2 shift = fract(float(frameCounter % 65536) * vec2(0.75487767, 0.56984029));
    // Invert the 8 x 8 equal-solid-angle histogram. The residual is uniform inside
    // the selected bin, so it also supplies its elevation sample.
    float u = (float(rayIndex) + shift.x) / float(SETTING_HAND_SH_RAYS);
    uint bin = 0u;
    for (uint step = 32u; step > 0u; step >>= 1u) {
        if (cumulative[bin + step - 1u] <= u) bin += step;
    }
    float low = bin == 0u ? 0.0 : cumulative[bin - 1u];
    float mass = cumulative[bin] - low;
    float z = 1.0 - 0.25 * (float(bin >> 3u) + (u - low) / mass);
    float phi = (2.0 * PI / 8.0) * (float(bin & 7u) + fract(float(rayIndex) * 0.618034 + shift.y));
    vec3 dir = vec3(cos(phi) * sqrt(1.0 - z*z), z, sin(phi) * sqrt(1.0 - z*z));
    vec3 origin = coords_pos_viewToWorld(vec3(0.0), gbufferModelViewInverse) + cameraPosition;
    restir_InitialCandidate c = restir_initialCandidate_makeVoxelFallback(coords_dir_worldToView(dir), 64.0 * mass / (4.0 * PI));
    gi_resolveRay(c, uval_renderImageSizeI / 2, vec3(0.0), origin, dir);
    if (c.hitDistance == RESTIR_INITIAL_CANDIDATE_ENVIRONMENT) {
        AtmosphereParameters atm = getAtmosphereParameters();
        SkyViewLutParams sky = atmospherics_air_lut_setupSkyViewLutParams(atm, dir);
        c.radiance = atmospherics_air_lut_sampleSkyViewLUT(atm, sky, 0.0).inScattering;
        #ifdef SETTING_GI_MC_SKYLIGHT_ATTENUATION
        c.radiance *= saturate(float(eyeBrightnessSmooth.y) / 240.0);
        #endif
    }
    directions[lane] = dir;
    // The SH reduction multiplies by 4 pi / ray count. Correct here for
    // the guide's density relative to the uniform sphere (64 equal-area bins).
    vec3 weighted = c.radiance / (64.0 * mass);
    radiances[lane] = weighted;
    sampledBin[lane] = bin;
    intensity[lane] = max(weighted.r, max(weighted.g, weighted.b));
    barrier();
    float binSum = 0.0;
    if (lane >= sampledBin[0] && lane <= sampledBin[63]) {
        for (int i = 0; i < 64; ++i) {
            if (sampledBin[i] == lane) binSum += intensity[i];
        }
    }
    handGuidePartial[gl_WorkGroupID.x][lane] = binSum;
    if (lane < 9u) {
        vec3 sum = vec3(0.0);
        for (int i = 0; i < 64; ++i) sum += radiances[i] * handSHBasis(int(lane), directions[i]);
        handIncidentPartial[gl_WorkGroupID.x][lane] = vec4(sum, 0.0);
    }
}
