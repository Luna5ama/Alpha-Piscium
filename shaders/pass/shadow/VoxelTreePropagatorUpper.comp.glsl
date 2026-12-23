#include "/base/SsboBindings.glsl"

// Builds the 64-tree levels above Level 3 after VoxelTreePropagatorLower.
// Each thread reduces the 64 L3 children of one L4 node. Thread 0 then builds the
// L5 root for the grids that have one.

#define VOXEL_TREE_DATA_MODIFIER buffer
#include "/techniques/voxel/Voxelization.glsl"

layout(std430, binding = SSBO_BINDING_VOXEL_TREE) VOXEL_TREE_DATA_MODIFIER VoxelTreeData {
    uvec2 voxel_tree[];       // VOXEL_TREE_TOTAL uvec2 entries
};

layout(local_size_x = 64) in;
const ivec3 workGroups = ivec3(1, 1, 1);

const uint L4_COUNT = uint(VOXEL_TREE_OFFSET_L3 - VOXEL_TREE_OFFSET_L4);

uvec2 voxel_childMask(uint childBase, uint childCount) {
    uvec2 mask = uvec2(0u);
    for (uint c = 0u; c < childCount; c++) {
        uvec2 child = voxel_tree[childBase + c];
        if ((child.x | child.y) != 0u) {
            mask[c >> 5u] |= 1u << (c & 31u);
        }
    }
    return mask;
}

void main() {
    uint tid = gl_LocalInvocationID.x;

    if (tid < L4_COUNT) {
        voxel_tree[uint(VOXEL_TREE_OFFSET_L4) + tid] = voxel_childMask(uint(VOXEL_TREE_OFFSET_L3) + tid * 64u, 64u);
    }

    #if VOXEL_TREE_TOP_LEVEL == 5
    memoryBarrierBuffer();
    barrier();

    if (tid == 0u) {
        voxel_tree[uint(VOXEL_TREE_OFFSET_L5)] = voxel_childMask(uint(VOXEL_TREE_OFFSET_L4), L4_COUNT);
    }
    #endif
}
