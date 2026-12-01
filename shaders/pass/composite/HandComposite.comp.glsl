#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_vote : enable
layout(local_size_x = 16, local_size_y = 16) in;
#include "/util/Celestial.glsl"
#include "/util/GBufferData.glsl"
#include "/util/Material.glsl"
#include "/util/Hash.glsl"
#include "/util/Mat2.glsl"
#include "/techniques/Lighting.glsl"
#include "/techniques/atmospherics/air/RaymarchScreenViewAtmosphere.glsl"
#include "/techniques/atmospherics/water/Constants.glsl"
#include "/techniques/ReceiverShadow.glsl"
#include "/techniques/ReceiverLighting.glsl"
#include "/techniques/VisibleHand.glsl"
#include "/techniques/HandSH.glsl"
#include "/techniques/gi/ResampleMaterial.glsl"

const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);
layout(rgba16f) uniform image2D uimg_main;
uniform sampler2D colortex26;
shared uint tileHasHand;

vec3 shadeHand(ivec2 p, bool glass, float z, vec3 background) {
    lighting_gData = gbufferData_init();
    gbufferData1_unpack(glass ? texelFetch(colortex22,p,0) : texelFetch(colortex19,p,0), lighting_gData);
    gbufferData2_unpack(glass ? texelFetch(colortex23,p,0) : texelFetch(colortex20,p,0), lighting_gData);
    Material m = material_decode(lighting_gData);
    m.emissive += receiverGlint(texelFetch(colortex26, p, 0), m.albedo);
    vec2 uv = coords_texelToUV(p, uval_renderImageSizeRcp) - uval_taaJitterUV;
    vec3 pos = coords_toViewCoord(uv, z, global_camProjInverse);
    vec3 n = lighting_gData.normal;
    vec3 v = normalize(-pos);
    vec3 fresnel = fresnel_evalMaterial(m, saturate(dot(n, v)));
    vec3 giNormal = resampleMaterial_resolveNormal(lighting_gData.geomNormal, n, v);
    float NoV = saturate(dot(giNormal, v));
    vec3 diffuse = handIncident(coords_dir_viewToWorld(giNormal), 2.0/3.0, 0.25);
    float gloss = 1.0 - m.roughness;
    vec3 indirectSpec = mix(diffuse, handIncident(coords_dir_viewToWorld(reflect(-v, giNormal)), gloss, gloss*gloss), gloss);
    vec3 specAlbedo = splitSumSpecularLUT(m.f0RGB, m.f82TintRGB, NoV, m.roughness);
    float diffuseAlbedo = resampleMaterial_uniformDiffuseAlbedo(resampleMaterial_fromMaterial(m), NoV);
    float visible = float(dot(lighting_gData.geomNormal, v) > 0.0);
    vec4 transmission = glass ? texelFetch(colortex24,p,0) : vec4(0);
    vec3 light = visible * diffuse * m.albedo * diffuseAlbedo;
    vec4 shadow = compShadow(p, z, lighting_gData, 1.0);
    vec4 unusedDiffuse = vec4(0), unusedEmissive = vec4(0);
    doLighting(p, m, pos, n, shadow, light, unusedDiffuse, unusedEmissive);
    light *= 1.0 - transmission.a;
    light += visible * indirectSpec * specAlbedo;
    ScatteringResult medium = scatteringResult_init();
    if (isEyeInWater == 1) {
        medium.transmittance = exp(-length(pos) * WATER_EXTINCTION);
        medium.inScattering = diffuse * WATER_SCATTERING / max(WATER_EXTINCTION, vec3(1e-5)) * (1.0 - medium.transmittance);
    } else {
        medium = raymarchScreenViewAtmosphere(p, 0.0, z, 2u, rand_stbnVec1(p, frameCounter));
    }
    vec3 through = transmission.rgb * (1.0 - fresnel);
    return light * medium.transmittance + medium.inScattering * (1.0 - through) + background * through;
}
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    int layer = 0;
    if (all(lessThan(p, uval_renderImageSizeI))) layer = handLayer(p);
    // All lanes reach the shared cache barrier, including the partial edge groups.
    uint i = gl_LocalInvocationIndex;
    if (i == 0u) tileHasHand = 0u;
    barrier();
    bool anyHand = subgroupAny(layer != 0);
    if (subgroupElect() && anyHand) atomicOr(tileHasHand, 1u);
    barrier();
    if (tileHasHand == 0u) return;
    for (uint k = i; k < RTWSM_IMAP_SIZE; k += 256u) {
        shared_warpTexelX[k] = persistent_rtwsm_warp_fetch(ivec2(k, 0)).r;
        shared_warpTexelY[k] = persistent_rtwsm_warp_fetch(ivec2(k, 1)).r;
    }
    barrier();
    if (layer == 0) return;
    vec4 color = imageLoad(uimg_main,p);
    float solid = texelFetch(colortex21,p,0).r;
    if (solid < 0.0) color.rgb = shadeHand(p,false,solid,color.rgb);
    if (layer == 2) color.rgb = shadeHand(p,true,texelFetch(colortex25,p,0).r,color.rgb);
    imageStore(uimg_main,p,vec4(clamp(color.rgb,vec3(0),vec3(FP16_MAX)),color.a));
}
