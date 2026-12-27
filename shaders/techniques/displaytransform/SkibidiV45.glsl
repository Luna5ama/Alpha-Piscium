#include "SkibidiJz.glsl"

uniform sampler2D usam_skibidiCurves;
uniform sampler3D usam_skibidiAnchor;
uniform sampler3D usam_skibidiBlueAnchor;
const mat3 skAP0To2020 = mat3(1.4904095205, -.08016749979, .0032276311892, -.26617091926, 1.1821671211,
                              -.034776475744, -.22423860133, -.10199962124, 1.0315488446);
const mat3 skAP0ToXYZ = mat3(.93827984924, .33736889082, .0011739508494, -.0044514458123, .72952156668,
                             -.003710706402, .016627523556, -.066890457499, 1.0915945064);

float skMin(vec3 rgb) {
    return min(rgb.r, min(rgb.g, rgb.b));
}
float skMax(vec3 rgb) {
    return max(rgb.r, max(rgb.g, rgb.b));
}
float skRamp(float x) {
    x = clamp(x, 0., 1.);
    return x * x * x * (10. + x * (-15. + 6. * x));
}
#include "SkibidiLookWeights.glsl"
vec3 skAnchor(vec3 rgb) {
    float hi = skMax(rgb), lo = skMin(rgb), mag = max(abs(lo), abs(hi));
    if (hi <= 0.)
        return vec3(0.);
    float span = hi - lo;
    float h = hi == rgb.r ? rgb.g - rgb.b : (hi == rgb.g ? 2. * span + rgb.b - rgb.r : 4. * span + rgb.r - rgb.g);
    h = span > 0. ? fract(h / (6. * span)) : 0.;
    float r = (1. - atan(lo, hi) * 1.27323954474) / 3.;
    float exposure = log2(mag);
    float level = clamp((exposure + 24.) / 40., 0., 1.);
    vec3 pos = (vec3(h, r, level) * vec3(192., 96., 160.) + .5) / vec3(194., 97., 161.);
    vec3 anchor = textureLod(usam_skibidiAnchor, pos, 0.).rgb;
    // The v43 surface changes sharply around the Rec.2020 blue cusp. A local
    // table resolves that slope without increasing the resolution everywhere.
    vec3 uv = (vec3(h, r, exposure) - vec3(.651, .292, -5.)) / vec3(.048, .092, 8.);
    if (all(greaterThan(uv, vec3(0.))) && all(lessThan(uv, vec3(1.)))) {
        vec3 guard = smoothstep(vec3(0.), vec3(.16), min(uv, 1. - uv));
        vec3 bluePos = (uv * vec3(80., 80., 64.) + .5) / vec3(82., 81., 65.);
        anchor = mix(anchor, textureLod(usam_skibidiBlueAnchor, bluePos, 0.).rgb, guard.x * guard.y * guard.z);
    }
    return anchor * min(mag * 16777216., 1.);
}
// Regular 5-degree knots plus the six Rec.2020 corner directions.
float skCurveRow(float degrees) {
    float cell = floor(degrees * .2), start = 5. * cell, end = start + 5., row = cell;
    const float corner[6] = float[6](7.65001531, 83.576253, 140.200368, 187.650015, 263.576253, 320.200368);
    for (int i = 0; i < 6; ++i) {
        float c = corner[i];
        if (degrees >= c) {
            row += 1.;
            start = max(start, c);
        } else
            end = min(end, c);
    }
    return (row + (degrees - start) / (end - start) + .5) / 79.;
}
// Apply after V44's highlight taper and envelope limit. The target is never
// larger, so the V44 setup tables remain conservative. h is the source u'v'
// angle in degrees. t is Jz relative to D65 at 100 nit.
float skV45Rank(float h, float t, float q, float sat) {
    #ifdef AP_HDR_OUTPUT
    // Keep the separately limited HDR anchor on its reviewed response.
    return q;
    #else
    // Half strength at Neutral, full at the package Look. Fade back out
    // toward the slider maximum so deliberately vivid Looks retain range.
    float strength = .20 * smoothstep(.8, 1.2, sat) * (1. - smoothstep(1.3, 2., sat));
    float yellow = smoothstep(38., 58., h) * (1. - smoothstep(80., 106., h));
    float light = smoothstep(.40, .86, t);
    // Protect near-gray and the highly saturated edge. Even at full strength
    // d(q * (1 - strength * interior)) / dq is at least 1 - .20 * 27/16.
    float interior = smoothstep(0., .60, q) * (1. - smoothstep(.60, .90, q));
    return q * (1. - strength * yellow * light * interior);
    #endif
}

vec3 skV45Anchor(vec3 ap0, vec3 raw, vec3 gain, vec3 bias, vec3 power, float sat) {
    vec3 encoded = skAnchor(raw);
    vec3 graded = pow(max(encoded * gain + bias, 0.), power);
    float luma = dot(graded, vec3(.2126, .7152, .0722));
    graded = clamp(luma + sat * (graded - luma), 0., 1.);
    vec3 lin = colors_eotf(COLORS_TF_SRGB, graded);
    if (sat == 0. || skMax(graded) == skMin(graded))
        return lin;

    vec3 jab = skJab(lin);
    float current = length(jab.yz);
    vec3 xyz = skAP0ToXYZ * ap0;
    const vec3 denWeights = vec3(1., 15., 3.);
    vec3 white = rec709ToXYZ() * vec3(1.);
    float den = dot(xyz, denWeights), whiteDen = dot(white, denWeights);
    vec2 uv = vec2(4., 9.) * (xyz.xy - white.xy * (den / whiteDen));
    float angle = dot(uv, uv) > 0. ? atan(uv.y, uv.x) : 0.;
    float h = fract(angle / 6.28318530718 + 1.) * 360.;
    float r = den > 0. ? max(1. - skMin(raw) * whiteDen / den, 0.) : 0.;
    float row = skCurveRow(h);
    vec2 q = textureLod(usam_skibidiCurves, vec2((min(r, 1.) * 1024. + .5) / 1025., row), 0.).rb;
    if (r > 1.) {
        vec2 prev = textureLod(usam_skibidiCurves, vec2(1023.5 / 1025., row), 0.).rb;
        q += .035 * (1. - exp(-max(q - prev, 0.) * (1024. / .035) * (r - 1.)));
    }
    vec2 envelope = textureLod(usam_skibidiCurves, vec2((jab.x * 1024. + .5) / 1025., row), 0.).ga;
    float w, guard;
    skLookWeights(gain, bias, power, sat, w, guard);
    float rank = mix(q.x, q.y, w);
    rank *= 1. - .15 * skRamp((jab.x - .52) / .41) * (1. - rank);
    vec2 ray = vec2(cos(angle) * .25, sin(angle) / 9.);
    vec3 delta = vec3(ray, (-ray.x - 15. * ray.y) / 3.);
    float width = skMin(inverse(rec709ToXYZ()) * delta) / skMin(inverse(skAnchorToXYZ()) * delta);
    float outer = mix(envelope.x, envelope.y, w) * sat / (1. + .3 * w) * width;
    if (guard > 0.) {
        float level = 1. - sqrt(max(1. - jab.x, 0.));
        float cap = persistent_skibidiEnvelope_sample(vec2(row, (level * 256. + .5) / 257.)).r;
        float start = .93 * cap, band = .07 * cap, excess = max(outer - start, 0.);
        float limited = min(outer, start) + band * excess / max(length(vec2(band, excess)), 1e-20);
        outer = mix(outer, limited, guard);
    }
    float target = skV45Rank(h, jab.x, rank, sat) * outer;
    float scale = skMax(abs(inverse(rec709ToXYZ()) * xyz));
    float confidence =
        skRamp((den / max(whiteDen * scale, 1e-30) - .025) / .075) * skRamp(xyz.y / max(scale * .035, 1e-30));
    confidence *= (1. - skRamp((r - 1.08) / .52)) * skRamp((current - 1e-12) / .999e-9);
    if (skMax(gain) > skMin(gain) || skMax(bias) > skMin(bias) || skMax(power) > skMin(power))
        confidence *= skRamp(r / .08);
    vec2 dir = jab.yz / max(current, 1e-15);
    float radius = mix(current, target, confidence);
    vec3 rgb = skTargetRGB(jab.x, dir * radius);
    if (skMin(rgb) < 0. || skMax(rgb) > 1.) {
        float ah = fract(atan(dir.y, dir.x) / 6.28318530718 + 1.);
        float cap =
            persistent_skibidiShell_sample((vec2(ah, jab.x) * vec2(512., 256.) + .5) / vec2(513., 257.)).r;
        rgb = skTargetRGB(jab.x, dir * min(cap, radius));
    }
    #ifdef AP_HDR_OUTPUT
    return clamp(rgb, 0., 1.);
    #else
    return inverse(rec709ToXYZ()) * skAnchorToXYZ() * clamp(rgb, 0., 1.);
    #endif
}

#ifdef AP_HDR_OUTPUT
#include "SkibidiHDR.glsl"
#endif

vec3 drt_skibidi_ap0(vec3 ap0) {
    ap0 = mix(ap0, sign(ap0) * 65504., isinf(ap0));
    ap0 = mix(ap0, vec3(0.), isnan(ap0));
    vec3 raw = skAP0To2020 * ap0;
    vec3 gain, bias, power;
    float sat;
    displayLookParameters(gain, bias, power, sat);
    vec3 anchor = skV45Anchor(ap0, raw, gain, bias, power, sat);
    #ifdef AP_HDR_OUTPUT
    float peak = hdrPeakRatio();
    vec3 rec2020 = skHDRFromAnchor(raw, anchor, 1. / peak, sat);
    return skHDRToLinear709(rec2020) * peak;
    #else
    return anchor;
    #endif
}
