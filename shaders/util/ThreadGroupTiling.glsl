#ifndef INCLUDE_util_ThreadGroupTiling_glsl
#define INCLUDE_util_ThreadGroupTiling_glsl a

#include "Morton.glsl"

#ifdef THREAD_GROUP_TILING_WRITER
layout(std430, binding = 7) writeonly buffer ThreadGroupTilingData {
    uvec2 ssbo_threadGroupTiling[];
};
#else
layout(std430, binding = 7) readonly buffer ThreadGroupTilingData {
    uvec2 ssbo_threadGroupTiling[];
};
#endif

uvec2 threadGroupTiling_dimensions() {
    return uvec2((uval_renderImageSizeI + 15) / 16);
}

#ifndef THREAD_GROUP_TILING_WRITER
bool threadGroupTiling_lookup(out uvec2 coordinate) {
    uvec2 dimensions = threadGroupTiling_dimensions();
    uint index = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    // Iris can round a relative dispatch up to one additional row or column.
    if (index >= dimensions.x * dimensions.y) return false;
    coordinate = ssbo_threadGroupTiling[index];
    return true;
}
#endif

#endif
