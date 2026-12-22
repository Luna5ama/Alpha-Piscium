#ifndef INCLUDE_techniques_TAAInput_glsl
#define INCLUDE_techniques_TAAInput_glsl a

#include "/util/AgxInvertible.glsl"

// Depth of field and its debug view work on the finished linear image, so TAAPrepare converts it after them.
// Otherwise the last pass that writes a pixel stores it converted.
#if defined(SETTING_DOF) || SETTING_DEBUG_OUTPUT == 1
#define TAA_INPUT_SEPARATE_PASS a
#endif

vec3 taaInput_fromLinear(vec3 color) {
    return agxInvertible_forward(color * exp2(global_aeData.expValues.z));
}

#endif
