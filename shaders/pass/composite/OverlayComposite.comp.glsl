layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(1.0, 1.0);

#include "/techniques/debug/DebugOutput.glsl"
#include "/techniques/debug/DebugFinalOutput.glsl"
#include "/util/Colors.glsl"
#include "/util/Coords.glsl"
#ifdef SETTING_DOF_SHOW_FOCUS_PLANE
#include "/techniques/DOFDepth.glsl"
#endif

layout(rgba16f) restrict uniform image2D uimg_main;

#ifdef SETTING_TAA
layout(rgba16f) uniform writeonly image2D uimg_rgba16f;
#endif

void main() {
    ivec2 texelPos = ivec2(gl_GlobalInvocationID.xy);
    if (all(lessThan(texelPos, uval_mainImageSizeI))) {
        vec4 outputColor = texelFetch(usam_main, texelPos, 0);

        #if defined(SETTING_TAA) && SETTING_DEBUG_OUTPUT == 0
        history_temporalAppearance_store(texelPos, outputColor);
        outputColor.a = 1.0;
        #endif
        ivec2 renderPixel = render_fromOutputPixel(texelPos);
        vec4 basicColor = texelFetch(usam_overlays, renderPixel, 0);
        outputColor.rgb = mix(outputColor.rgb, basicColor.rgb, basicColor.a);

        #ifdef SETTING_DOF_SHOW_FOCUS_PLANE
        float viewZ = dofVisibleViewZ(renderPixel);
        float alpha = float(viewZ < -global_focusDistance);
        outputColor.rgb = mix(outputColor.rgb, vec3(1.0, 0.0, 1.0), alpha * 0.25);
        #endif

        #if SETTING_DEBUG_OUTPUT == 4
        debugOutput(texelPos, outputColor);
        #endif
        #ifdef SETTING_DEBUG_TEXT_OUTPUT
        debugFinalOutput(texelPos, outputColor);
        #endif

        imageStore(uimg_main, texelPos, outputColor);
    }
}
