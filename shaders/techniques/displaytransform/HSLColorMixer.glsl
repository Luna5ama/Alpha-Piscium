#ifndef INCLUDE_techniques_displaytransform_HSLColorMixer_glsl
#define INCLUDE_techniques_displaytransform_HSLColorMixer_glsl a

float _displaytransform_hslcolormixer_hueToRgb(float p, float q, float t) {
    if (t < 0.0) t += 1.0;
    if (t > 1.0) t -= 1.0;
    if (t < 1.0 / 6.0) return p + (q - p) * 6.0 * t;
    if (t < 0.5) return q;
    if (t < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    return p;
}

vec3 _displaytransform_hslcolormixer_hsl2rgb(vec3 hsl) {
    float h = hsl.x / 360.0;
    float s = hsl.y;
    float l = hsl.z;
    if (s < 1.0e-6) return vec3(l);

    float q = l < 0.5 ? l * (1.0 + s) : l + s - l * s;
    float p = 2.0 * l - q;
    return vec3(
        _displaytransform_hslcolormixer_hueToRgb(p, q, h + 1.0 / 3.0),
        _displaytransform_hslcolormixer_hueToRgb(p, q, h),
        _displaytransform_hslcolormixer_hueToRgb(p, q, h - 1.0 / 3.0)
    );
}

vec3 _displaytransform_hslcolormixer_rgb2hsl(vec3 c) {
    float maxC = max(c.r, max(c.g, c.b));
    float minC = min(c.r, min(c.g, c.b));
    float delta = maxC - minC;

    float l = (maxC + minC) * 0.5;
    float s = delta < 1.0e-6 ? 0.0 : delta / (1.0 - abs(2.0 * l - 1.0));

    float h;
    if (delta < 1.0e-6) {
        h = 0.0;
    } else if (maxC == c.r) {
        h = mod((c.g - c.b) / delta, 6.0);
    } else if (maxC == c.g) {
        h = (c.b - c.r) / delta + 2.0;
    } else {
        h = (c.r - c.g) / delta + 4.0;
    }
    h *= 60.0;
    if (h < 0.0) h += 360.0;

    return vec3(h, s, l);
}

const ivec3 HSL_RED = ivec3(SETTING_HCM_RED_HUE, SETTING_HCM_RED_SAT, SETTING_HCM_RED_LUM);
const ivec3 HSL_ORANGE = ivec3(SETTING_HCM_ORANGE_HUE, SETTING_HCM_ORANGE_SAT, SETTING_HCM_ORANGE_LUM);
const ivec3 HSL_YELLOW = ivec3(SETTING_HCM_YELLOW_HUE, SETTING_HCM_YELLOW_SAT, SETTING_HCM_YELLOW_LUM);
const ivec3 HSL_GREEN = ivec3(SETTING_HCM_GREEN_HUE, SETTING_HCM_GREEN_SAT, SETTING_HCM_GREEN_LUM);
const ivec3 HSL_AQUA = ivec3(SETTING_HCM_AQUA_HUE, SETTING_HCM_AQUA_SAT, SETTING_HCM_AQUA_LUM);
const ivec3 HSL_BLUE = ivec3(SETTING_HCM_BLUE_HUE, SETTING_HCM_BLUE_SAT, SETTING_HCM_BLUE_LUM);
const ivec3 HSL_MAGENTA = ivec3(SETTING_HCM_MAGENTA_HUE, SETTING_HCM_MAGENTA_SAT, SETTING_HCM_MAGENTA_LUM);
const ivec3 HSL_PINK = ivec3(SETTING_HCM_PINK_HUE, SETTING_HCM_PINK_SAT, SETTING_HCM_PINK_LUM);

#ifdef SETTING_HCM_COLOR_MIXER
const bool HSL_ACTIVE = any(notEqual(HSL_RED | HSL_ORANGE | HSL_YELLOW | HSL_GREEN |
                                     HSL_AQUA | HSL_BLUE | HSL_MAGENTA | HSL_PINK, ivec3(0)));
#else
const bool HSL_ACTIVE = false;
#endif

// Interpolate only the two neighboring anchors. Pink wraps through red at 360 degrees.
vec3 hslAdjustment(float hue) {
    if (hue < 30.0)  return mix(vec3(HSL_RED), vec3(HSL_ORANGE), hue / 30.0);
    if (hue < 60.0)  return mix(vec3(HSL_ORANGE), vec3(HSL_YELLOW), (hue - 30.0) / 30.0);
    if (hue < 120.0) return mix(vec3(HSL_YELLOW), vec3(HSL_GREEN), (hue - 60.0) / 60.0);
    if (hue < 180.0) return mix(vec3(HSL_GREEN), vec3(HSL_AQUA), (hue - 120.0) / 60.0);
    if (hue < 240.0) return mix(vec3(HSL_AQUA), vec3(HSL_BLUE), (hue - 180.0) / 60.0);
    if (hue < 300.0) return mix(vec3(HSL_BLUE), vec3(HSL_MAGENTA), (hue - 240.0) / 60.0);
    if (hue < 330.0) return mix(vec3(HSL_MAGENTA), vec3(HSL_PINK), (hue - 300.0) / 30.0);
    return mix(vec3(HSL_PINK), vec3(HSL_RED), (hue - 330.0) / 30.0);
}

vec3 displaytransform_hslcolormixer_apply(vec3 color, vec3 linear) {
    vec3 hsl = _displaytransform_hslcolormixer_rgb2hsl(color);
    if (hsl.y < 1.0e-6) return color;

    // The sliders span +/-60 degrees of hue, 0-2x saturation and an endpoint-preserving lightness curve.
    vec3 shift = hslAdjustment(hsl.x) * vec3(0.6, 0.01, 0.01);
    // Keep lightness stable when a near-neutral hue comes from half-float rounding.
    // Measure chroma in linear RGB so the fade is independent of the grading transfer.
    float high = max(linear.r, max(linear.g, linear.b));
    float chroma = high - min(linear.r, min(linear.g, linear.b));
    shift.z *= smoothstep(high / 1024.0, high / 512.0, chroma);
    if (all(equal(shift, vec3(0.0)))) return color;

    hsl.x = mod(hsl.x + shift.x, 360.0);
    hsl.y = saturate(hsl.y * (1.0 + shift.y));
    hsl.z = saturate(hsl.z + shift.z * 2.0 * hsl.z * (1.0 - hsl.z));

    return _displaytransform_hslcolormixer_hsl2rgb(hsl);
}

#endif
