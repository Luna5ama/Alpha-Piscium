#ifndef INCLUDE_DOF_DEPTH
#define INCLUDE_DOF_DEPTH

#include "/techniques/textile/CSR32F.glsl"
#include "/techniques/VisibleHand.glsl"

float dofVisibleViewZ(ivec2 p) {
    float solid = texelFetch(colortex21, p, 0).r;
    float glass = texelFetch(colortex25, p, 0).r;
    if (solid < 0.0 || glass < 0.0) {
        return (solid < 0.0 && glass < 0.0) ? max(solid, glass) : min(solid, glass);
    }
    float water = texelFetch(usam_csr32f, csr32f_tile1_texelToTexel(p), 0).r;
    float translucent = texelFetch(usam_csr32f, csr32f_tile3_texelToTexel(p), 0).r;
    return max(texelFetch(usam_gbufferSolidViewZ, p, 0).r, -min(water, translucent));
}
#endif
