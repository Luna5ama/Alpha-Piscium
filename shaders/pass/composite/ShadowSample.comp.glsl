/*
    References:
        [ROS12] Rosen, Paul. "Rectilinear Texture Warping for Fast Adaptive Shadow Mapping". 2012.
            https://www.cspaul.com/publications/Rosen.2012.I3D.pdf
        [MYE21] Myers, Kevin. "Shadows of Cold War: A scalable approach to shadowing". 2021.
            https://research.activision.com/publications/2021/10/shadows-of-cold-war--a-scalable-approach-to-shadowing
*/
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_vote : enable
#extension GL_KHR_shader_subgroup_clustered : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#define GLOBAL_DATA_MODIFIER buffer

#include "/techniques/atmospherics/water/Constants.glsl"
#include "/techniques/HiZCheck.glsl"
#include "/util/Celestial.glsl"
#include "/util/Material.glsl"
#include "/util/Hash.glsl"
#include "/util/Mat2.glsl"
#include "/util/Rand.glsl"
#include "/util/GBufferData.glsl"
#include "/util/ThreadGroupTiling.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);

#ifdef DISTANT_HORIZONS
uniform sampler2D dhDepthTex0;
#endif

layout(rgba16f) uniform restrict image2D uimg_rgba16f;
layout(r32i) uniform iimage2D uimg_fr32f;
layout(rgba16f) uniform restrict image2D uimg_translucentColor;
layout(rgba32ui) uniform restrict writeonly uimage2D uimg_rgba32ui;
layout(r32f) uniform restrict image2D uimg_r32f;

#include "/techniques/rtwsm/Backward.glsl"

#if SETTING_RECEIVER_FILTER > 0
#define WORLD_FILTER_SHADOW
layout(rgba16f) uniform writeonly image2D uimg_receiverWater;
vec3 receiverWaterSlope = vec3(0.0);
#endif
#include "/techniques/ReceiverShadow.glsl"

void main() {
    uint localThreadIdx = gl_LocalInvocationIndex;
    shared_warpTexelX[localThreadIdx] = persistent_rtwsm_warp_fetch(ivec2(localThreadIdx, 0)).r;
    shared_warpTexelY[localThreadIdx] = persistent_rtwsm_warp_fetch(ivec2(localThreadIdx, 1)).r;
    barrier();

    uvec2 swizzledWGPos;
    if (!threadGroupTiling_lookup(swizzledWGPos)) return;
    uvec2 workGroupOrigin = swizzledWGPos << 4u;

    uint threadIdx = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    ivec2 texelPos = ivec2(workGroupOrigin + morton_8bDecode(threadIdx));

    if (all(lessThan(texelPos, uval_renderImageSizeI))) {
        float viewZ = hiz_groupGroundCheckSubgroupLoadViewZ(swizzledWGPos.xy, 4, texelPos);

        if (viewZ > -65536.0) {
            GBufferData gData = gbufferData_init();
            gbufferData1_unpack(texelFetch(usam_gbufferSolidData1, texelPos, 0), gData);
            gbufferData2_unpack(texelFetch(usam_gbufferSolidData2, texelPos, 0), gData);
            #ifdef SETTING_RTWSM_B
            rtwsm_backward(texelPos, viewZ, gData);
            #endif
            vec4 shadowValue = compShadow(texelPos, viewZ, gData, transient_bendShadow_fetch(texelPos).r);
            shadowValue = clamp(shadowValue, 0.0, FP16_MAX);
            transient_shadow_store(texelPos, shadowValue);
            #ifdef WORLD_FILTER_SHADOW
            imageStore(uimg_receiverWater, texelPos, vec4(receiverWaterSlope, 0.0));
            #endif
        }
    }
}
