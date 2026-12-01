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

const ivec3 workGroups = ivec3(1, 1, 1);
shared vec3 directions[64];
shared vec3 radiances[64];
void main() {
    voxel_initShared();
    uint lane = gl_LocalInvocationIndex;
    vec2 shift = fract(float(frameCounter % 65536) * vec2(0.75487767, 0.56984029));
    float z = 1.0 - 2.0 * fract((float(lane) + 0.5) / 64.0 + shift.x);
    float phi = 6.2831853 * fract(float(lane) * 0.618034 + shift.y);
    vec3 dir = vec3(cos(phi) * sqrt(1.0 - z*z), z, sin(phi) * sqrt(1.0 - z*z));
    vec3 origin = coords_pos_viewToWorld(vec3(0.0), gbufferModelViewInverse) + cameraPosition;
    restir_InitialCandidate c = restir_initialCandidate_makeVoxelFallback(coords_dir_worldToView(dir), 1.0 / (4.0 * PI));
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
    radiances[lane] = c.radiance;
    barrier();
    if (lane < 9u) {
        vec3 sum = vec3(0.0);
        for (int i = 0; i < 64; ++i) sum += radiances[i] * handSHBasis(int(lane), directions[i]);
        vec4 old = handIncidentSH[lane];
        float history = old.w * float(distance(cameraPosition, previousCameraPosition) < 16.0) * (0.01 * SETTING_HAND_SH_HISTORY);
        handIncidentSH[lane] = vec4(mix(sum * (4.0 * PI / 64.0), old.rgb, history), 1.0);
    }
}
