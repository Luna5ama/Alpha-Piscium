#define GLOBAL_DATA_MODIFIER buffer
#include "/Base.glsl"
layout(local_size_x = 1) in;
const ivec3 workGroups = ivec3(1, 1, 1);

void main() {
    // Allocation has published all face indices before this dispatch.
    global_dispatchSize3 = uvec4((rc_entryCounter + 127u) / 128u, 1u, 1u, 0u);
}
