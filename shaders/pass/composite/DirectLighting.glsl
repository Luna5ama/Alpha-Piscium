#extension GL_KHR_shader_subgroup_ballot : enable

#include "/techniques/atmospherics/air/Constants.glsl"
#include "/techniques/atmospherics/air/lut/API.glsl"
#include "/techniques/HiZCheck.glsl"
#include "/techniques/gi/Common.glsl"
#include "/techniques/Lighting.glsl"
#include "/util/Celestial.glsl"
#include "/util/Colors.glsl"
#include "/util/BitPacking.glsl"
#include "/util/NZPacking.glsl"
#include "/util/Morton.glsl"
#include "/util/ThreadGroupTiling.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);

layout(rgba16f) uniform writeonly image2D uimg_main;
layout(rgba8) uniform restrict image2D uimg_overlays;
layout(rgba16f) uniform restrict image2D uimg_rgba16f;
layout(rgba16f) uniform restrict image2D uimg_temp3;
layout(rgba8) uniform restrict writeonly image2D uimg_rgba8;
layout(rg32ui) uniform restrict writeonly uimage2D uimg_rg32ui;
layout(rgba32ui) uniform restrict writeonly uimage2D uimg_rgba32ui;

#include "/techniques/atmospherics/SkyComposite.glsl"

#if SETTING_RECEIVER_FILTER > 0
#define WORLD_FILTER_LIGHT
uniform sampler2D usam_receiverFiltered;
#include "/techniques/ReceiverCaustic.glsl"
#endif
#include "/techniques/ReceiverLighting.glsl"

void main() {
    uvec2 swizzledWGPos;
    if (!threadGroupTiling_lookup(swizzledWGPos)) return;
    uvec2 workGroupOrigin = swizzledWGPos << 4u;
    uint threadIdx = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uvec2 mortonPos = morton_8bDecode(threadIdx);
    uvec2 mortonGlobalPosU = workGroupOrigin + mortonPos;
    ivec2 texelPos = ivec2(mortonGlobalPosU);

    if (all(lessThan(texelPos, uval_renderImageSizeI))) {

        vec4 mainOut = vec4(0.0);

        float viewZ = hiz_groupGroundCheckSubgroupLoadViewZ(swizzledWGPos.xy, 4, texelPos);
        vec2 screenPos = coords_texelToUV(texelPos, uval_renderImageSizeRcp) - uval_taaJitterUV;
        vec3 viewPos = coords_toViewCoord(screenPos, viewZ, global_camProjInverse);
        ScatteringResult sctrResult = atmospherics_skyComposite(texelPos, viewPos);

        if (viewZ > -65536.0) {
            gbufferData1_unpack(texelFetch(usam_gbufferSolidData1, texelPos, 0), lighting_gData);
            gbufferData2_unpack(texelFetch(usam_gbufferSolidData2, texelPos, 0), lighting_gData);
            transient_lmCoord_store(texelPos, vec4(lighting_gData.lmCoord, 0.0, 0.0));
            Material material = material_decode(lighting_gData);
            material.emissive += receiverGlint(texelFetch(usam_temp4, texelPos, 0), material.albedo);

            vec4 giOut1 = vec4(0.0);
            vec4 giOut2 = vec4(0.0);

            if (lighting_gData.materialID == 65534u) {
                mainOut = vec4(material.albedo * 0.01, 2.0);
                giOut1 = vec4(0.0);
            } else {
                // Specular MB later
                doLighting(texelPos, material, viewPos, lighting_gData.normal, transient_shadow_fetch(texelPos), mainOut.rgb, giOut1, giOut2);
            }
            giOut1.rgb += transient_gi2Reprojected_fetch(texelPos).rgb * min(material.albedo, 0.95);

            giOut1.rgb = clamp(giOut1.rgb, 0.0, FP16_MAX);
            giOut2.rgb = clamp(giOut2.rgb, 0.0, FP16_MAX);

            uvec4 giRadianceInput = uvec4(0u);
            giRadianceInput.x = colors_workingColorToFP16Luv(giOut1.rgb);
            giRadianceInput.y = colors_workingColorToFP16Luv(giOut2.rgb);
            transient_giRadianceInputs_store(texelPos, giRadianceInput);
        } else {
            vec4 temp6Out = texelFetch(usam_overlays, texelPos, 0);
            mainOut = celestial_render(texelPos, temp6Out);

            #ifdef SETTING_CONSTELLATIONS
            imageStore(uimg_overlays, texelPos, temp6Out);
            #endif
            mainOut.rgb = scatteringResult_apply(sctrResult, mainOut.rgb);

            transient_giRadianceInputs_store(texelPos, uvec4(0u));
            transient_lmCoord_store(texelPos, vec4(0.0));
        }

        mainOut.rgb = clamp(mainOut.rgb, 0.0, FP16_MAX);
        imageStore(uimg_main, texelPos, mainOut);
    }
}
