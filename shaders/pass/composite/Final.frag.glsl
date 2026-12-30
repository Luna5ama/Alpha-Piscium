#include "/base/TextOptions.glsl"
#include "/util/Dither.glsl"
#include "/util/Rand.glsl"
#include "/base/Configs.glsl"

#if MC_VERSION >= 260400 && !defined(IRIS_VULKAN)
// Iris on 26.4 OpenGL allocates colortex with a zero-sized last mip level at most resolutions, and
// OpenGL drops image writes to such incomplete textures. Generating the mip chain completes it.
const bool colortex0MipmapEnabled = true;
#ifdef SETTING_CONSTELLATIONS
const bool colortex6MipmapEnabled = true;
#endif
#endif

layout(location = 0) out vec4 rt_out;

void main() {
    ivec2 texelPos = ivec2(gl_FragCoord.xy);
    float ditherNoise = rand_IGN(texelPos, frameCounter);
    rt_out = texelFetch(usam_main, texelPos, 0);
    #if !defined(SETTING_DOF_SHOW_FOCUS_PLANE) && !defined(SETTING_DEBUG_TEXT_OUTPUT) && SETTING_DEBUG_OUTPUT != 4
    vec4 overlayColor = texelFetch(usam_overlays, texelPos, 0);
    rt_out.rgb = mix(rt_out.rgb, overlayColor.rgb, overlayColor.a);
    #endif
    rt_out = dither_u8(rt_out, ditherNoise);
}