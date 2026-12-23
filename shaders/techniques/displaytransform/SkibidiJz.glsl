// Safdar 2017 Jzazbz at 100 nit, relative to the equal-Jz D65 gray.
uniform sampler2D usam_skibidiGray;
uniform sampler2D usam_skibidiCones;
const float skJWhite = 0.1671734277;
const mat3 skXYZToLms =
    mat3(.674207838, .14928416, .07094108, .38279934, .73962834, .174768, -.047570458, .0833273, .67097002);
const mat3 skLmsToXYZ = mat3(1.6613730558, -.3250758740, -.0909828110, -.9145230923, 1.5718470384, -.3127282905,
                             .2313620767, -.2182538319, 1.5227665613);
const mat3 skOpponent = mat3(.5, 3.524, .199076, .5, -4.066708, 1.096799, 0., .542708, -1.295875);
const mat3 skFromOpponent =
    mat3(1., 1., 1., .13860504327, -.13860504327, -.096019242026, .058047316156, -.058047316156, -.81189189606);
vec2 skGray(float t) {
    return textureLod(usam_skibidiGray, vec2((clamp(t, 0., 1.) * 1024. + .5) / 1025., .5), 0.).rg;
}
vec3 skJab(vec3 rgb) {
    vec3 lms = skXYZToLms * rec709ToXYZ() * rgb;
    vec3 x = (sqrt(clamp(lms * .5, 0., 1.)) * 8192. + .5) / 8193.;
    vec3 cone = vec3(textureLod(usam_skibidiCones, vec2(x.r, .5), 0.).r,
                     textureLod(usam_skibidiCones, vec2(x.g, .5), 0.).r,
                     textureLod(usam_skibidiCones, vec2(x.b, .5), 0.).r);
    vec3 jab = skOpponent * cone;
    jab.x = clamp(.44 * jab.x / (1. - .56 * jab.x) / skJWhite, 0., 1.);
    jab.yz -= skGray(jab.x);
    return jab;
}
float skConeInverse(float x) {
    float p = clamp(x / .65, 0., 1.) * 8192.;
    int lo = min(int(p), 8191);
    float a = texelFetch(usam_skibidiCones, ivec2(lo, 0), 0).g;
    float b = texelFetch(usam_skibidiCones, ivec2(lo + 1, 0), 0).g;
    return fma(p - float(lo), b - a, a);
}
mat3 skAnchorToXYZ() {
    // HDR extends the 100-nit BT.709 anchor before allocating display gamut.
    #if defined(HDR_MOD_INSTALLED) && defined(HDR_ENABLED)
    return rec709ToXYZ();
    #else
    return targetGamutToXYZ();
    #endif
}
vec3 skTargetRGB(float t, vec2 ab) {
    float j = t * skJWhite;
    vec3 cone = skFromOpponent * vec3(j / (.44 + .56 * j), ab + skGray(t));
    vec3 lms = vec3(skConeInverse(cone.r), skConeInverse(cone.g), skConeInverse(cone.b));
    return inverse(skAnchorToXYZ()) * skLmsToXYZ * lms;
}
