#ifndef INCLUDE_VISIBLE_HAND
#define INCLUDE_VISIBLE_HAND
uniform usampler2D colortex19;
uniform usampler2D colortex20;
uniform sampler2D colortex21;
uniform usampler2D colortex22;
uniform usampler2D colortex23;
uniform sampler2D colortex24;
uniform sampler2D colortex25;

int handLayer(ivec2 p) {
    float solid = texelFetch(colortex21, p, 0).r;
    float z = texelFetch(colortex25, p, 0).r;
    if (z < 0.0 && (solid == 0.0 || z >= solid)) return 2;
    return solid < 0.0 ? 1 : 0;
}
float visibleDepth(ivec2 p) {
    float solid = texelFetch(colortex21, p, 0).r;
    float translucent = texelFetch(colortex25, p, 0).r;
    if (solid < 0.0 && translucent < 0.0) return max(solid, translucent);
    if (solid < 0.0) return solid;
    if (translucent < 0.0) return translucent;
    return texelFetch(usam_gbufferSolidViewZ, p, 0).r;
}
uvec4 visibleMaterial1(ivec2 p) {
    int layer = handLayer(p);
    if (layer == 2) return texelFetch(colortex22, p, 0);
    if (layer == 1) return texelFetch(colortex19, p, 0);
    return texelFetch(usam_gbufferSolidData1, p, 0);
}
uvec4 visibleMaterial2(ivec2 p) {
    int layer = handLayer(p);
    if (layer == 2) return texelFetch(colortex23, p, 0);
    if (layer == 1) return texelFetch(colortex20, p, 0);
    return texelFetch(usam_gbufferSolidData2, p, 0);
}
#endif
