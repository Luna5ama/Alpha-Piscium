#include "/util/Colors.glsl"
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

#include "TargetGamut.glsl"
#include "DisplayLookParameters.glsl"

#if SETTING_DRT_TYPE == 0
#include "SkibidiV46.glsl"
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
    return drt_psychov(ap0, 1.0, 0u);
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

// Return SDR output codes or signed, paper-relative linear BT.709 for HDR Mod.
vec3 displayGrade(vec3 rgb) {
    // Both switches and all sliders are compile-time settings. A neutral panel must
    // not send the image through a different color space or clip wide highlights.
    if (!PCC_ACTIVE && !HSL_ACTIVE) {
        #ifdef AP_HDR_OUTPUT
        return rgb;
        #else
        vec3 linear = colors_colorspaces_convert(COLORS_COLORSPACES_SRGB, COLORS_OUTPUT_COLORSPACE, rgb);
        return colors_oetf(COLORS_OUTPUT_TF, saturate(linear));
        #endif
    }

    vec3 source = colors_colorspaces_convert(COLORS_COLORSPACES_SRGB, COLORS_GRADING_COLORSPACE, rgb);
    // The generated matrices use rounded primaries. Keep the neutral axis at equal RGB.
    source /= colors_colorspaces_convert(COLORS_COLORSPACES_SRGB, COLORS_GRADING_COLORSPACE, vec3(1.0));
    vec3 graded = displaytransform_primarycolorcalibration_apply(source);
    #ifndef AP_HDR_OUTPUT
    graded = saturate(graded);
    #endif

    if (HSL_ACTIVE) {
        #ifdef AP_HDR_OUTPUT
        // Fit black, paper white and all three channels into [0,1] for HSL.
        // The mapping is the identity in range. Undo it after the edit.
        float low = min(0.0, min(graded.r, min(graded.g, graded.b)));
        float span = max(1.0, max(graded.r, max(graded.g, graded.b))) - low;
        #else
        const float low = 0.0, span = 1.0;
        #endif
        vec3 unit = (graded - low) / span;
        vec3 encoded = colors_oetf(COLORS_GRADING_TF, unit);
        vec3 mixed = displaytransform_hslcolormixer_apply(encoded, unit);
        #if !defined(AP_HDR_OUTPUT) && COLORS_GRADING_TF == COLORS_OUTPUT_TF
        // Skip the transfer round trip for identical primaries, including sRGB and Rec.709.
        const mat3 toOutput = colors_colorspaces_convert(COLORS_GRADING_COLORSPACE, COLORS_OUTPUT_COLORSPACE, mat3(1.0));
        if (toOutput == mat3(1.0)) return mixed;
        #endif
        if (any(notEqual(mixed, encoded))) {
            graded = low + span * colors_eotf(COLORS_GRADING_TF, saturate(mixed));
        }
    }

    #ifdef AP_HDR_OUTPUT
    // Convert only the edit. Untouched wide colors avoid a lossy round trip.
    return rgb + colors_colorspaces_convert(COLORS_GRADING_COLORSPACE, COLORS_COLORSPACES_SRGB, (graded - source));
    #else
    vec3 outputRGB = colors_colorspaces_convert(COLORS_GRADING_COLORSPACE, COLORS_OUTPUT_COLORSPACE, graded);
    return colors_oetf(COLORS_OUTPUT_TF, saturate(outputRGB));
    #endif
}

vec3 displayGraded(vec3 scene) {
    vec3 base = displayLinear(scene);
    vec3 rgb = displayGrade(base);

    #if SETTING_DRT_TYPE == 0
    #ifdef AP_HDR_OUTPUT
    // Skibidi applies the Look and gamut mapping inside the transform. Limit only new edits.
    if ((PCC_ACTIVE || HSL_ACTIVE) && any(notEqual(rgb, base))) rgb = limitHDRGamut(rgb, hdrPeakRatio());
    #endif
    #elif defined(AP_HDR_OUTPUT)
    #if SETTING_TONE_MAPPING_LOOK != 0
    vec3 encoded = sign(rgb) * colors_oetf(COLORS_TF_SRGB, abs(rgb));
    encoded = displayLook(encoded);
    rgb = sign(encoded) * colors_eotf(COLORS_TF_SRGB, abs(encoded));
    #endif
    rgb = limitHDRGamut(rgb, hdrPeakRatio());
    #else
    rgb = saturate(displayLook(saturate(rgb)));
    #endif
    return rgb;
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
