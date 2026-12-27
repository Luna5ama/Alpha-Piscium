// Scene-aware HDR expansion from drt-bench a69ad38e, hdr_from_anchor.
// Formation is peak-relative Rec.2020. The game transport is paper-white-relative BT.709.
const vec3 skHDR2020Y = vec3(.26270021201, .67799807152, .05930171647);
const vec3 skHDR709Y = vec3(.21263900587, .71516867877, .07219231536);
const vec3 skHDRUvDen = vec3(4.57746122847, 10.39880605552, 4.24136189534);
const vec3 skHDRUvU = vec3(1.64227300797, -1.47872825670, -.16354475127);
const vec3 skHDRUvV = vec3(.22058528875, 1.23201384438, -1.45259913313);
const mat3 skHDR2020To709 = mat3(
    1.66049100211, -.12455047452, -.01815076335,
    -.58764113879, 1.13289989713, -.10057889801,
    -.07284986332, -.00834942260, 1.11872966136
);
const mat3 skHDR709To2020 = mat3(
    .627403895935, .069097289358, .016391438875,
    .329283038378, .919540395075, .088013307877,
    .043313065687, .011362315566, .895595253248
);

float skHDRDiv(float a, float b) {
    return b > 0. ? a / b : 0.;
}

float skHDRShoulder(float value, float knee) {
    if (value <= knee)
        return 1.;
    float band = 1. - knee;
    float excess = value - knee;
    return (knee + band * excess / (band + excess)) / value;
}

float skHDRRadius(vec3 rgb, float den) {
    // Subtract neutral analytically to keep the two offsets stable near white.
    vec3 delta = rgb - vec3(rgb.g);
    return skHDRDiv(length(vec2(dot(delta, skHDRUvU), dot(delta, skHDRUvV))), den);
}

vec3 skHDRSourceChroma(vec3 raw, vec3 positive, float positiveY, float y) {
    float low = skMin(raw);
    float floorWidth = .02 * (skMax(raw) - low);
    float floorValue = .5 * (length(vec2(low, floorWidth)) + low);
    vec3 source = raw - vec3(low) + vec3(floorValue);
    if (low < 0.) {
        float epsilon2 = .0004 * dot(positive * positive, skHDR2020Y);
        vec3 hyp = sqrt(raw * raw + epsilon2);
        vec3 negative = epsilon2 / max(2. * (hyp - raw), vec3(1e-30));
        vec3 repaired = mix((raw + hyp) * .5, negative, lessThan(raw, vec3(0.))) / 1.000099990002;
        float weight = smoothstep(0., 1., skHDRDiv(dot(raw, skHDR2020Y), positiveY));
        source = mix(repaired, source, weight);
    }
    vec3 aboveLow = source - vec3(skMin(source));
    float meanAboveLow = dot(aboveLow, skHDR2020Y);
    float sourceY = dot(source, skHDR2020Y);
    // One scene-reference budget for every display peak.
    float budget = 1. / (1. + sourceY * .203);
    float endRatio = skHDRDiv(max(skMax(aboveLow) - meanAboveLow, 0.), meanAboveLow);
    float room = 1. - y;
    float capacity = min(1., skHDRDiv(budget * room, length(vec2(room, budget * y * endRatio))));
    return vec3(y * (1. - capacity)) + skHDRDiv(y * capacity, sourceY) * source;
}

vec3 skHDRFromAnchor(vec3 raw, vec3 anchor709, float white, float saturation) {
    float s = clamp(dot(anchor709, skHDR709Y), 0., 1.);
    if (s <= 0. || s >= 1.)
        return vec3(s);
    float gray = .18 * white;
    float exponent = .82 / (1. - gray);
    vec2 terms = pow(vec2(s, (.18 / .82) * (1. - s)), vec2(exponent));
    float y = mix(white * s, terms.x / (terms.x + ((1. - gray) / gray) * terms.y), smoothstep(.18, 1., s));
    if (y >= 1. || saturation == 0.)
        return vec3(min(y, 1.));

    // Keep the chosen Look's SDR chromaticity as the upper bound at any peak.
    vec3 anchor = (skHDR709To2020 * anchor709) * (y / s);
    float ceiling = skHDRRadius(anchor, dot(anchor, skHDRUvDen));
    if (ceiling <= 1e-12)
        return vec3(y);

    vec3 positive = max(raw, 0.);
    float positiveY = dot(positive, skHDR2020Y);
    float outside = max(-skMin(skHDR2020To709 * positive), 0.);
    float deficit = skHDRDiv(outside, positiveY + outside);
    float purity = clamp((s - skMin(anchor709)) / s, 0., 1.);
    // Respect reduced Look saturation for the scene-color contribution as well.
    float amount = mix(.25 * (1. - white) * purity, 1., deficit) * min(saturation, 1.);
    vec3 target = mix(anchor, skHDRSourceChroma(raw, positive, positiveY, y), amount);

    float den = dot(target, skHDRUvDen);
    float fraction = ceiling / max(ceiling, skHDRRadius(target, den));
    // Convert a projective chromaticity change to a constant-Y RGB ray scale.
    float neutralDen = y * dot(vec3(1.), skHDRUvDen);
    float scale = skHDRDiv(fraction * neutralDen, mix(den, neutralDen, fraction));
    float excursion = scale * max(skMax(target) - y, 0.);
    scale *= skHDRShoulder(skHDRDiv(excursion, 1. - y), .8);
    return mix(vec3(y), target, clamp(scale, 0., 1.));
}

vec3 skHDRToLinear709(vec3 rec2020) {
    #if SETTING_TARGET_GAMUT == 2
    return skHDR2020To709 * rec2020;
    #else
    mat3 targetToXYZ = targetGamutToXYZ();
    vec3 target = inverse(targetToXYZ) * rec2020ToXYZ() * rec2020;
    float y = clamp(dot(rec2020, skHDR2020Y), 0., 1.);
    vec3 delta = target - vec3(y);
    float upper = max(1. - y, 1e-12);
    float lower = max(y, 1e-12);
    float occupancy = max(skMax(delta) / upper, -skMin(delta) / lower);
    if (occupancy > .8) {
        vec3 sourceDelta = rec2020 - vec3(y);
        float sourceOccupancy = max(skMax(sourceDelta) / upper, -skMin(sourceDelta) / lower);
        float bound = occupancy / max(sourceOccupancy, 1e-14);
        if (bound > 1.) {
            // Map the Rec.2020 boundary to the selected D65 display boundary
            // through a continuous shoulder with positive slope.
            float t = (occupancy - .8) / .2;
            float slope = 1. - .2 / (bound - .8);
            float mapped = min(.8 + .2 * t / (1. + slope * t), 1.);
            target = vec3(y) + delta * (mapped / occupancy);
        }
    }
    return inverse(rec709ToXYZ()) * targetToXYZ * clamp(target, 0., 1.);
    #endif
}
