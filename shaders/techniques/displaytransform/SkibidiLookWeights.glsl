void skLookWeights(vec3 gain, vec3 bias, vec3 power, float sat, out float w, out float guard) {
    vec3 gs = gain - 1., ps = power - 1., gc = gain - 1.05, pc = power - 1.1;
    float dN = dot(gs, gs) + dot(ps, ps) + dot(bias, bias) + (sat - 1.) * (sat - 1.);
    float dC = dot(gc, gc) + dot(pc, pc) + dot(bias, bias) + (sat - 1.3) * (sat - 1.3);
    w = dN / (dN + dC);
    mat3 delta = targetGamutToXYZ() - rec709ToXYZ();
    float gamut = dot(delta[0], delta[0]) + dot(delta[1], delta[1]) + dot(delta[2], delta[2]);
    guard = skRamp(sqrt(min(dN, dC) + 4. * gamut) * 10.);
}
