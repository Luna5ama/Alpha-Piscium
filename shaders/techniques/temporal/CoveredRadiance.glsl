#ifndef INCLUDE_techniques_temporal_CoveredRadiance_glsl
#define INCLUDE_techniques_temporal_CoveredRadiance_glsl a

// All three mini-floats reserve their largest exponent, so this word cannot encode a ray.
const uint TEMPORAL_NO_RAY = 0x7fffffffu;

// Positive mini-floats with 5 exponent bits and 5/6/5 mantissa bits.
// The high bit selects this estimate for the exposed, moving leaf interior.
uint temporal_packRadiance(vec3 color, bool visible) {
    color = clamp(color, 0.0, 64512.0);
    uint rg = packHalf2x16(color.rg);
    uint b = packHalf2x16(vec2(color.b, 0.0));
    uint red = min(((rg & 65535u) + 16u) >> 5u, 991u);
    uint green = min(((rg >> 16u) + 8u) >> 4u, 1983u);
    uint blue = min((b + 16u) >> 5u, 991u);
    return red | (green << 10u) | (blue << 21u) | (uint(visible) << 31u);
}

vec3 temporal_unpackRadiance(uint encoded) {
    uint rg = ((encoded & 1023u) << 5u) | (((encoded >> 10u) & 2047u) << 20u);
    return vec3(unpackHalf2x16(rg), unpackHalf2x16(((encoded >> 21u) & 1023u) << 5u).x);
}

uint temporal_currentRadiance(ivec2 p) {
    if ((frameCounter & 1) == 0) return history_temporalRadianceEven_fetch(p).x;
    return history_temporalRadianceOdd_fetch(p).x;
}

vec3 temporal_previousRadiance(ivec2 p) {
    uint encoded;
    if ((frameCounter & 1) == 0) encoded = history_temporalRadianceOdd_fetch(p).x;
    else encoded = history_temporalRadianceEven_fetch(p).x;
    return temporal_unpackRadiance(encoded);
}
#endif
