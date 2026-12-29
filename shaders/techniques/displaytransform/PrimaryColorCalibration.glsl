#ifndef INCLUDE_techniques_displaytransform_PrimaryColorCalibration_glsl
#define INCLUDE_techniques_displaytransform_PrimaryColorCalibration_glsl a

#ifdef SETTING_PRIMARY_COLOR_CALIBRATION
const bool PCC_ACTIVE = (SETTING_PCC_RED_HUE | SETTING_PCC_GREEN_HUE | SETTING_PCC_BLUE_HUE |
                         SETTING_PCC_RED_SAT | SETTING_PCC_GREEN_SAT | SETTING_PCC_BLUE_SAT) != 0;
#else
const bool PCC_ACTIVE = false;
#endif

vec3 displaytransform_primarycolorcalibration_apply(vec3 color) {
    if (!PCC_ACTIVE) return color;

    // ColorSpaces uses row vectors. The three entries of x (and y) below are the
    // respective chromaticities of red, green and blue. All depend only on settings.
    const mat3 primaries = colors_colorspaces_convert(COLORS_GRADING_COLORSPACE, COLORS_COLORSPACES_CIE_XYZ, mat3(1.0));
    const vec3 white = vec3(1.0) * primaries;
    const vec2 center = white.xy / (white.x + white.y + white.z);
    const vec3 sumXYZ = primaries[0] + primaries[1] + primaries[2];
    const vec3 dx = primaries[0] / sumXYZ - center.x;
    const vec3 dy = primaries[1] / sumXYZ - center.y;
    const vec3 angle = radians(vec3(SETTING_PCC_RED_HUE, SETTING_PCC_GREEN_HUE, SETTING_PCC_BLUE_HUE) * 0.25);
    const vec3 scale = 1.0 + vec3(SETTING_PCC_RED_SAT, SETTING_PCC_GREEN_SAT, SETTING_PCC_BLUE_SAT) * 0.01;
    const vec3 u = (dx * cos(angle) - dy * sin(angle)) * scale;
    const vec3 v = (dx * sin(angle) + dy * cos(angle)) * scale;

    // The barycentric weights of white must be orthogonal to both xy offsets.
    // Two primaries at -100 saturation coincide at white. Preserve luma in that case.
    const vec3 areas = cross(u, v);
    const float total = dot(areas, vec3(1.0));
    const bool collapsed = abs(total) < 1.0e-6;
    if (collapsed) return vec3(colors_colorspaces_luma(COLORS_GRADING_COLORSPACE, color));
    const vec3 weights = areas * (dot(white, vec3(1.0)) / (collapsed ? 1.0 : total));
    const vec3 x = weights * (u + center.x);
    const vec3 y = weights * (v + center.y);

    // Invert the same RGB basis to avoid errors from separately rounded XYZ tables.
    // Cofactors let GLSL fold the whole calibration matrix at compile time.
    const vec3 yz = cross(primaries[1], primaries[2]);
    const mat3 cofactors = mat3(yz, cross(primaries[2], primaries[0]), cross(primaries[0], primaries[1]));
    const mat3 toRGB = transpose(cofactors) / dot(primaries[0], yz);
    const mat3 calibration = mat3(x, y, weights - x - y) * toRGB;
    // A gray input stays exactly neutral.
    return color.b + (color - color.b) * calibration;
}

#endif
