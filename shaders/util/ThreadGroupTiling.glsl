#include "/base/SsboBindings.glsl"

#include "Morton.glsl"

layout(std430, binding = SSBO_BINDING_THREAD_GROUP_TILING) readonly buffer ThreadGroupTilingData {
    uvec2 ssbo_threadGroupTiling[];
};