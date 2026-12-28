#ifndef INCLUDE_util_SurfaceDepth_glsl
#define INCLUDE_util_SurfaceDepth_glsl a

#include "/util/GBufferData.glsl"

// Shadow maps and the voxel grid describe the mesh. Only a displaced
// terrain fragment owns the corresponding texel in the uncleared base depth.
float gbuffer_surfaceViewZ(ivec2 texelPos, float viewZ, bool displaced) {
    #ifdef PARALLAX_VIEWZ
    if (displaced) {
        return texelFetch(usam_gbufferParallaxBaseViewZ, texelPos, 0).r;
    }
    #endif
    return viewZ;
}

float gbuffer_surfaceViewZ(ivec2 texelPos, float viewZ) {
    #ifdef PARALLAX_VIEWZ
    if (viewZ > -65536.0) {
        GBufferData data = gbufferData_init();
        gbufferData2_unpack(texelFetch(usam_gbufferSolidData2, texelPos, 0), data);
        return gbuffer_surfaceViewZ(texelPos, viewZ, data.parallaxDisplaced);
    }
    #endif
    return viewZ;
}

#endif
