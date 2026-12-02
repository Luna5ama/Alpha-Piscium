#include "/util/FullScreenComp.glsl"
#include "/techniques/atmospherics/air/Constants.glsl"
#include "/techniques/atmospherics/air/lut/API.glsl"
#include "/techniques/Lighting.glsl"
#include "/techniques/ReceiverCaustic.glsl"
#include "/techniques/ReceiverLighting.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);
layout(rgba16f) uniform writeonly image2D uimg_receiverRaw;

void main() {
    if (any(greaterThanEqual(texelPos, uval_renderImageSizeI))) return;
    vec4 signal = vec4(-1.0);
    float z = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).r;
    if (z > -65536.0) {
        #ifdef SETTING_WATER_CAUSTICS
        if (any(greaterThan(texelFetch(usam_receiverWater, texelPos, 0).rgb, vec3(0.0)))) {
            signal.a = transient_caustics_final_fetch(texelPos).r;
        }
        #endif
        gbufferData1_unpack(texelFetch(usam_gbufferSolidData1, texelPos, 0), lighting_gData);
        gbufferData2_unpack(texelFetch(usam_gbufferSolidData2, texelPos, 0), lighting_gData);
        Material m = material_decode(lighting_gData);
        if (m.sss > 0.0 && lighting_gData.materialID != 65534u) {
            vec2 uv = coords_texelToUV(texelPos, uval_renderImageSizeRcp) - uval_taaJitterUV;
            vec3 pos = coords_toViewCoord(uv, z, global_camProjInverse);
            vec4 shadow = transient_shadow_fetch(texelPos);
            shadow.rgb = receiverApplyCaustic(shadow.rgb, texelPos, signal.a);
            signal.rgb = clamp(receiverLight(texelPos, m, pos, lighting_gData.normal, shadow).sss, 0.0, FP16_MAX);
        }
    }
    imageStore(uimg_receiverRaw, texelPos, signal);
}
