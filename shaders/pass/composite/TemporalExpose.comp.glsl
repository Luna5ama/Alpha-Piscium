#include "/techniques/temporal/History.glsl"
#include "/techniques/debug/DebugOutput.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(rgba16f) uniform restrict writeonly image2D uimg_main;

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pixel, uval_mainImageSizeI))) return;
    vec4 color = temporal_currentColor(pixel);
    #if SETTING_DEBUG_OUTPUT == 2
    debugOutput(pixel, color);
    #endif
    vec3 exposed = clamp(color.rgb * exp2(global_aeData.cameraEV), 0.0, FP16_MAX);
    imageStore(uimg_main, pixel, vec4(exposed, 1.0));
}
