#include "/base/TextOptions.glsl"
#include "/util/Dither.glsl"
#include "/util/Rand.glsl"
#include "/base/Configs.glsl"

layout(location = 0) out vec4 rt_out;

void main() {
    ivec2 texelPos = ivec2(gl_FragCoord.xy);
    float ditherNoise = rand_IGN(texelPos, frameCounter);
    rt_out = texelFetch(usam_main, texelPos, 0);
    #if !defined(SETTING_DOF_SHOW_FOCUS_PLANE) && !defined(SETTING_DEBUG_TEXT_OUTPUT) && SETTING_DEBUG_OUTPUT != 4
    vec4 overlayColor = texelFetch(usam_overlays, texelPos, 0);
    rt_out.rgb = mix(rt_out.rgb, overlayColor.rgb, overlayColor.a);
    #endif
    #if !defined(HDR_MOD_INSTALLED) || !defined(HDR_ENABLED)
    rt_out = dither_u8(rt_out, ditherNoise);
    #endif
}