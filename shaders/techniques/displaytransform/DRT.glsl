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
// Iris still loads the previously saved AgX value 4.
#elif SETTING_DRT_TYPE == 1 || SETTING_DRT_TYPE == 4
#include "AgX.glsl"
#elif SETTING_DRT_TYPE == 2
#include "OpenDRT.glsl"
#else
#include "Psychov30.glsl"
#endif

// Linear BT.709/D65. HDR RGB is signed and relative to game paper white.
vec3 displayLinear(vec3 scene) {
    vec3 ap0 = colors_colorspaces_convert(COLORS_WORKING_COLORSPACE, COLORS_COLORSPACES_ACES_AP0, scene);
    #if SETTING_DRT_TYPE == 0
    return drt_skibidi_ap0(ap0);
    #elif SETTING_DRT_TYPE == 1 || SETTING_DRT_TYPE == 4
    return drt_agx(scene);
    #elif SETTING_DRT_TYPE == 2
    return drt_openDRT(colors_colorspaces_convert(COLORS_COLORSPACES_ACES_AP0, COLORS_COLORSPACES_CIE_XYZ, ap0));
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

// Mix two already encoded output colors by their display-linear contribution.
vec3 displayMixOutputs(vec3 a, vec3 b, float weight) {
    #ifdef AP_HDR_OUTPUT
    vec3 x = sign(a) * colors_eotf(COLORS_TF_SRGB, abs(a));
    vec3 y = sign(b) * colors_eotf(COLORS_TF_SRGB, abs(b));
    vec3 linear = mix(x, y, weight);
    return sign(linear) * colors_oetf(COLORS_TF_SRGB, abs(linear));
    #else
    return colors_oetf(COLORS_OUTPUT_TF, mix(colors_eotf(COLORS_OUTPUT_TF, a),
        colors_eotf(COLORS_OUTPUT_TF, b), weight));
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
