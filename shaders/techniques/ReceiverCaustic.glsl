uniform sampler2D usam_receiverWater;

vec3 receiverApplyCaustic(vec3 shadow, ivec2 pixel, float photon) {
    if (photon < 0.0) return shadow;
    return max(shadow + texelFetch(usam_receiverWater, pixel, 0).rgb * (photon - 1.0), 0.0);
}
