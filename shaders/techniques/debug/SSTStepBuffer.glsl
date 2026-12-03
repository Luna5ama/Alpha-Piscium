#include "/base/SsboBindings.glsl"

layout(std430, binding = SSBO_BINDING_WORKING_BUFFER) buffer SSTStepBuffer {
    layout(offset = 31457280) vec4 ssbo_testBuffer[];
};
