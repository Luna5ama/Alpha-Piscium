#include "/util/Colors.glsl"
#include "/techniques/displaytransform/TargetGamut.glsl"
#include "/techniques/displaytransform/DisplayLookParameters.glsl"
#include "/techniques/displaytransform/SkibidiJz.glsl"

uniform sampler3D usam_skibidiFamily;
uniform sampler2D usam_skibidiCurves;
layout(r32f) writeonly uniform image2D uimg_skibidiEnvelope;
layout(local_size_x = 32) in;
const ivec3 workGroups = ivec3(79, 257, 1);
shared float bounds[32];

vec3 familyJab(float ev, vec2 row, vec3 gain, vec3 bias, vec3 power, float sat) {
    vec3 uvw = vec3((ev * 320. + .5) / 322., row);
    vec3 anchor = textureLod(usam_skibidiFamily, uvw, 0.).rgb;
    vec3 grade = pow(max(anchor * gain + bias, 0.), power);
    float y = dot(grade, vec3(.2126, .7152, .0722));
    return skJab(colors_eotf(COLORS_TF_SRGB, clamp(y + sat * (grade - y), 0., 1.)));
}
float skRamp(float x) {
    x = clamp(x, 0., 1.);
    return x * x * x * (10. + x * (-15. + 6. * x));
}
#include "/techniques/displaytransform/SkibidiLookWeights.glsl"

void main() {
    ivec2 dst = ivec2(gl_WorkGroupID.xy);
    uint lane = gl_LocalInvocationID.x;
    int knot = dst.x % 78;
    float u = 1. - float(dst.y) / 256., t = 1. - u * u;
    vec3 gain, bias, power;
    float sat, w, guard;
    displayLookParameters(gain, bias, power, sat);
    skLookWeights(gain, bias, power, sat, w, guard);
    if (guard <= 0. || t <= 0. || t >= 1.) {
        if (lane == 0u)
            imageStore(uimg_skibidiEnvelope, dst, vec4(0.));
        return;
    }
    float limit = .6;
    if (lane < 25u) {
        vec2 row = (vec2(float(lane), float(knot)) + .5) / vec2(25., 78.);
        float left = 0., right = 1.;
        for (int i = 0; i < 14; ++i) {
            float mid = .5 * (left + right);
            if (familyJab(mid, row, gain, bias, power, sat).x < t)
                left = mid;
            else
                right = mid;
        }
        vec2 ab = familyJab(.5 * (left + right), row, gain, bias, power, sat).yz;
        vec2 direction = ab / max(length(ab), 1e-20);
        float lo = 0., hi = .6;
        for (int i = 0; i < 18; ++i) {
            float mid = .5 * (lo + hi);
            vec3 rgb = skTargetRGB(t, direction * mid);
            if (all(greaterThanEqual(rgb, vec3(0.))) && all(lessThanEqual(rgb, vec3(1.))))
                lo = mid;
            else
                hi = mid;
        }
        float r = (float(lane) + 1.) / 25.;
        vec2 q = textureLod(usam_skibidiCurves, (vec2(r * 1024., float(knot)) + .5) / vec2(1025., 79.), 0.).rb;
        float rank = mix(q.x, q.y, w);
        rank *= 1. - .15 * skRamp((t - .52) / .41) * (1. - rank);
        limit = .94 * lo / max(rank, 1e-8);
    }
    bounds[lane] = limit;
    barrier();
    for (uint stride = 16u; stride > 0u; stride /= 2u) {
        if (lane < stride)
            bounds[lane] = min(bounds[lane], bounds[lane + stride]);
        barrier();
    }
    if (lane == 0u)
        imageStore(uimg_skibidiEnvelope, dst, vec4(bounds[0]));
}
