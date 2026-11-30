/*
 * The original Alpha Piscium analytical AgX curve (792ffe98a).
 * AgX by Troy Sobotka. Approximation from Benjamin Wrensch and linlin,
 * with the optimized contrast curve by GeForceLegend. See /licenses.
 */

#include "/util/AgxInvertible.glsl"

// Receives the same exposed working-space RGB as the other display transforms.
vec3 drt_agx_legacy(vec3 scene) {
    vec3 linear709 = colors_colorspaces_convert(
        COLORS_WORKING_COLORSPACE, COLORS_COLORSPACES_SRGB, max(scene, 0.0));
    vec3 inset = agx_mat * max(linear709, 0.0);

    // Middle gray is ten stops above the floor, at the curve's 20/33 pivot.
    const float logMin = -12.4739311883; // log2(0.18) - 10
    const float logRange = 16.5;
    vec3 x = saturate((log2(max(inset, exp2(logMin))) - logMin) / logRange);
    x -= 20.0 / 33.0;

    const float scale0 = 59.507875;
    const float scale1 = 69.862789;
    vec3 shadow = vec3(floatBitsToUint(x) >> 31);
    vec3 scale = scale1 + (scale0 - scale1) * shadow;
    vec3 power0 = 13.0 / 4.0 - 0.25 * shadow;
    vec3 power1 = -4.0 / 13.0 + (4.0 / 13.0 - 1.0 / 3.0) * shadow;
    vec3 contrast = 2.0 * x * pow(1.0 + scale * pow(abs(x), power0), power1) + 0.5;

    return colors_eotf(COLORS_TF_SRGB, agx_mat_inv * contrast);
}
