#include "/base/SsboBindings.glsl"

// Builds Level 3 of the 64-tree from the brick roots in Level 2.
// One workgroup per L3 node, one thread per L2 child. Shared atomics reduce the
// 64 children into a single 64-bit mask. VoxelTreePropagatorUpper builds the rest.

#define VOXEL_TREE_DATA_MODIFIER buffer
#include "/techniques/voxel/Voxelization.glsl"

layout(std430, binding = SSBO_BINDING_VOXEL_TREE) VOXEL_TREE_DATA_MODIFIER VoxelTreeData {
    uvec2 voxel_tree[];       // VOXEL_TREE_TOTAL uvec2 entries
};

layout(local_size_x = 64) in;
#if SETTING_VOXEL_GRID_SIZE == 16
const ivec3 workGroups = ivec3(64, 1, 1);
#elif SETTING_VOXEL_GRID_SIZE == 32
const ivec3 workGroups = ivec3(512, 1, 1);
#else
const ivec3 workGroups = ivec3(4096, 1, 1);
#endif

shared uint shLo;
shared uint shHi;

void main() {
    uint tid    = gl_LocalInvocationID.x;  // L2 child index within this L3 node (0..63)
    uint l3Node = gl_WorkGroupID.x;

    if (tid == 0u) {
        shLo = 0u;
        shHi = 0u;
    }
    barrier();

    // Each thread reads one L2 child and atomically sets its bit
    uvec2 child = voxel_tree[uint(VOXEL_TREE_OFFSET_L2) + l3Node * 64u + tid];
    if ((child.x | child.y) != 0u) {
        if (tid < 32u) atomicOr(shLo, 1u << tid);
        else           atomicOr(shHi, 1u << (tid - 32u));
    }
    barrier();

    if (tid == 0u) {
        voxel_tree[uint(VOXEL_TREE_OFFSET_L3) + l3Node] = uvec2(shLo, shHi);
    }
}
