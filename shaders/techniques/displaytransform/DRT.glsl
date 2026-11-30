#include "/util/Colors.glsl"
#include "TargetGamut.glsl"
#include "PrimaryColorCalibration.glsl"
#include "HSLColorMixer.glsl"

#if defined(HDR_MOD_INSTALLED) && defined(HDR_ENABLED)
#define AP_HDR_OUTPUT
uniform float HdrGamePaperWhiteBrightness;
uniform float HdrGamePeakBrightness;
uniform float HdrUIBrightness;

float hdrPeakRatio() {
    return max(HdrGamePeakBrightness / max(HdrGamePaperWhiteBrightness, 1.0), 1.0);
}
#endif

#include "DisplayLookParameters.glsl"

#if SETTING_DRT_TYPE == 0
#ifdef AP_HDR_OUTPUT
#include "Skibidi.glsl"
#else
#include "SkibidiV44.glsl"
#endif
#elif SETTING_DRT_TYPE == 1
#ifdef AP_HDR_OUTPUT
#include "AgXHDR.glsl"
#else
#include "AgXSDR.glsl"
#endif
#elif SETTING_DRT_TYPE == 2
#include "OpenDRT.glsl"
#elif SETTING_DRT_TYPE == 4
#include "LegacyAgX.glsl"
#else
#include "Psychov30.glsl"
#endif

// Linear BT.709/D65. HDR RGB is signed and relative to game paper white.
vec3 displayLinear(vec3 scene) {
    vec3 ap0 = colors_colorspaces_convert(COLORS_WORKING_COLORSPACE, COLORS_COLORSPACES_ACES_AP0, scene);
    #if SETTING_DRT_TYPE == 0
    return drt_skibidi_ap0(ap0);
    #elif SETTING_DRT_TYPE == 1
    vec3 encoded = blenderAgX(vec4(ap0, 1.0)).rgb;
    #ifdef AP_HDR_OUTPUT
    // The Blender formation LUT specifies a 1000-nit peak and 100-nit reference white.
    const float a = 0.17883277, b = 0.28466892, c = 0.55991073;
    vec3 e = mix(encoded * encoded / 3.0, (exp((encoded - c) / a) + b) / 12.0, greaterThan(encoded, vec3(0.5)));
    vec3 rgb = e * pow(max(dot(e, vec3(.2627, .6780, .0593)), 0.0), .2);
    float m = max(rgb.r, max(rgb.g, rgb.b));
    const float referenceWhite = 100.0 / 1000.0;
    float level = m <= referenceWhite ? m / referenceWhite
        : mix(1.0, hdrPeakRatio(), clamp((m - referenceWhite) / (1.0 - referenceWhite), 0.0, 1.0));
    rgb *= level / max(m, 1e-20);
    return colors_colorspaces_convert(COLORS_COLORSPACES_REC2020, COLORS_COLORSPACES_SRGB, rgb);
    #else
    return colors_eotf(COLORS_TF_SRGB, clamp(encoded, 0.0, 1.0));
    #endif
    #elif SETTING_DRT_TYPE == 2
    return drt_openDRT(colors_colorspaces_convert(COLORS_COLORSPACES_ACES_AP0, COLORS_COLORSPACES_CIE_XYZ, ap0));
    #elif SETTING_DRT_TYPE == 4
    return drt_agx_legacy(scene);
    #elif defined(AP_HDR_OUTPUT)
    return drt_psychov(ap0, hdrPeakRatio(), uint(!targetIsRec709()));
    #else
    return drt_psychov(ap0, 1.0, uint(samePrimaries(targetGamutToXYZ(), rec2020ToXYZ())));
    #endif
}

vec3 displayLook(vec3 val) {
    #if SETTING_TONE_MAPPING_LOOK == 0
    return val;
    #else
    vec3 slope, offset, power;
    float sat;
    displayLookParameters(slope,offset,power,sat);
    // ASC CDL
    vec3 adjusted = val * slope + offset;
    #ifdef AP_HDR_OUTPUT
    val = sign(adjusted) * pow(abs(adjusted), power);
    #else
    val = pow(max(adjusted, 0.0), power);
    #endif

    #ifdef AP_HDR_OUTPUT
    float luma = colors_colorspaces_luma(COLORS_COLORSPACES_SRGB, val);
    #else
    float luma = colors_colorspaces_luma(COLORS_OUTPUT_COLORSPACE, val);
    #endif

    return luma + sat * (val - luma);
    #endif
}

vec3 displayGraded(vec3 scene) {
    vec4 color = vec4(displayLinear(scene), 1.0);
    #ifdef AP_HDR_OUTPUT
    #if SETTING_TONE_MAPPING_LOOK != 0
    // One maps to the scene paper white. Retain signed wide-gamut channels and highlights above one.
    vec3 encoded = sign(color.rgb) * colors_oetf(COLORS_TF_SRGB, abs(color.rgb));
    encoded = displayLook(encoded);
    color.rgb = sign(encoded) * colors_eotf(COLORS_TF_SRGB, abs(encoded));
    #endif
    #else
    #if defined(SETTING_PRIMARY_COLOR_CALIBRATION) || defined(SETTING_HCM_COLOR_MIXER)
    {
        color.rgb = colors_colorspaces_convert(COLORS_COLORSPACES_SRGB, COLORS_GRADING_COLORSPACE, color.rgb);

        #ifdef SETTING_PRIMARY_COLOR_CALIBRATION
        color.rgb = displaytransform_primarycolorcalibration_apply(color.rgb);
        #endif

        color.rgb = saturate(color.rgb);
        color.rgb = colors_oetf(COLORS_GRADING_TF, color.rgb);

        #ifdef SETTING_HCM_COLOR_MIXER
        color.rgb = displaytransform_hslcolormixer_apply(color.rgb);
        #endif

        #if COLORS_GRADING_TF != COLORS_OUTPUT_TF || COLORS_GRADING_COLORSPACE != COLORS_OUTPUT_COLORSPACE
        color.rgb = saturate(color.rgb);
        color.rgb = colors_eotf(COLORS_GRADING_TF, color.rgb);
        #if COLORS_GRADING_COLORSPACE != COLORS_OUTPUT_COLORSPACE
        color.rgb = colors_colorspaces_convert(COLORS_GRADING_COLORSPACE, COLORS_OUTPUT_COLORSPACE, color.rgb);
        #endif
        color.rgb = saturate(color.rgb);
        color.rgb = colors_oetf(COLORS_OUTPUT_TF, color.rgb);
        #endif
    }
    #else
    {
        color.rgb = colors_colorspaces_convert(COLORS_COLORSPACES_SRGB, COLORS_OUTPUT_COLORSPACE, color.rgb);
        color.rgb = saturate(color.rgb);
        color.rgb = colors_oetf(COLORS_OUTPUT_TF, color.rgb);
    }
    #endif

    #if SETTING_DRT_TYPE != 0
    color.rgb = saturate(displayLook(saturate(color.rgb)));
    #endif
    #endif
    return color.rgb;
}

#ifdef AP_HDR_OUTPUT
vec3 displayEncodeHDR(vec3 linearColor) {
    vec3 scaled = linearColor * (HdrGamePaperWhiteBrightness / max(HdrUIBrightness, 1.0));
    return sign(scaled) * colors_oetf(COLORS_TF_SRGB, abs(scaled));
}
#endif

void _displaytransform_DRT_apply(inout vec4 color) {
    color.rgb = displayGraded(color.rgb);
    #ifdef AP_HDR_OUTPUT
    color.rgb = displayEncodeHDR(color.rgb);
    #endif
}

vec3 displayCoverage(vec3 backgroundScene, vec3 foregroundScene, float coverage) {
    vec3 foreground = displayGraded(foregroundScene);
    vec3 background = displayGraded(backgroundScene);
    #ifdef AP_HDR_OUTPUT
    return displayEncodeHDR(mix(background, foreground, coverage));
    #else
    foreground = colors_eotf(COLORS_OUTPUT_TF, foreground);
    background = colors_eotf(COLORS_OUTPUT_TF, background);
    return colors_oetf(COLORS_OUTPUT_TF, mix(background, foreground, coverage));
    #endif
}
