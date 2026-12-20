// Initialize the face atlas table and directional model bounds when the shader pack loads.
#include "/Base.glsl"
#define VOXEL_FACE_TEXCOORD_MODIFIER buffer
#include "/techniques/voxel/VoxelFaceTexcoords.glsl"
#include "/techniques/voxel/VoxelQuadMasks.glsl"

layout(rgba32ui) uniform restrict writeonly uimage2D uimg_frgba32ui;

layout(local_size_x = 256) in;
// Eight directional boxes per material cover the six face entries in the same dispatch.
const ivec3 workGroups = ivec3(512, 1, 1);

struct ModelBounds {
    vec3 lo;
    vec3 hi;
};

ModelBounds mergeBounds(ModelBounds a, ModelBounds b) {
    return ModelBounds(min(a.lo, b.lo), max(a.hi, b.hi));
}

float halfSurfaceArea(ModelBounds bounds) {
    vec3 size = max(bounds.hi - bounds.lo, vec3(0.0));
    return dot(size, size.yzx);
}

uint packBounds(ModelBounds bounds) {
    // Round outwards, including the tolerance used by the quad intersection.
    uvec3 lo = uvec3(clamp(floor((bounds.lo - 1e-5) * 31.0), 0.0, 31.0));
    uvec3 hi = uvec3(clamp(ceil((bounds.hi + 1e-5) * 31.0), 0.0, 31.0));
    return lo.x | (lo.y << 5u) | (lo.z << 10u) |
        (hi.x << 15u) | (hi.y << 20u) | (hi.z << 25u);
}

#include "/util/HardcodedPBR.glsl"

uint voxel_shadowMaterialFlags(uint material) {
    HardcodedPBR pbr = hardcodedpbr_decode(material);
    uint mapped = pbr.isKnown ? material : 0u;
    bool hasModel = texelFetch(usam_pbrLUT2, ivec2(63, int(mapped)), 0).x != 0u;
    return (pbr.tintIndex << 3u) | (uint(pbr.isKnown) << 2u)
        | (uint(pbr.isFullCube || hasModel || pbr.emissive > 0.0) << 1u) | uint(pbr.isFullCube);
}

vec3 axisAlignedExtent(float axis, vec2 halfSize) {
    return axis < 253.5 / 255.0 ? vec3(0.0, halfSize) :
        (axis < 254.5 / 255.0 ? vec3(halfSize.x, 0.0, halfSize.y) : vec3(halfSize, 0.0));
}

void buildQuadMasks(int index) {
    const int groupsPerRow = VOXEL_QUADS_PER_ROW / VOXEL_QUAD_GROUP;
    int rows = textureSize(usam_blockModelQuads, 0).y * groupsPerRow;
    if (index >= 3 * rows) return;
    int axis = index / rows;
    int row = index % rows;
    ivec2 first = ivec2((row % groupsPerRow) * VOXEL_QUAD_GROUP, row / groupsPerRow);
    uvec2 edges[VOXEL_QUAD_BINS];
    for (int i = 0; i < VOXEL_QUAD_BINS; ++i) edges[i] = uvec2(0u);
    for (int q = 0; q < 32 && first.x + q < VOXEL_QUADS_PER_ROW; ++q) {
        ivec2 tc = ivec2((first.x + q) * 2, first.y);
        vec4 centerAxis = texelFetch(usam_blockModelQuads, tc, 0);
        vec2 halfSize = texelFetch(usam_blockModelQuads, tc + ivec2(1, 0), 0).zw + 1e-6;
        float extent = axisAlignedExtent(centerAxis.w, halfSize)[axis];
        float lo = centerAxis[axis] - extent;
        float hi = centerAxis[axis] + extent;
        for (int i = 0; i < VOXEL_QUAD_BINS; ++i) {
            if (hi >= float(i) / float(VOXEL_QUAD_BINS)) edges[i].x |= 1u << q;
            if (lo <= float(i + 1) / float(VOXEL_QUAD_BINS)) edges[i].y |= 1u << q;
        }
    }
    // The first and last bins also include geometry just outside the unit block.
    edges[0].x = 0xffffffffu;
    edges[VOXEL_QUAD_BINS - 1].y = 0xffffffffu;
    // Each axis owns 36 consecutive words, so no texel is shared between invocations.
    uvec4 masks = uvec4(0u);
    for (int hi = 0; hi < VOXEL_QUAD_BINS; ++hi) {
        for (int lo = 0; lo <= hi; ++lo) {
            int column = axis * VOXEL_QUAD_INTERVALS + hi * (hi + 1) / 2 + lo;
            masks[column & 3] = edges[lo].x & edges[hi].y;
            if ((column & 3) == 3) {
                persistent_voxelQuadMasks_store(voxel_maskTexel(column, row), masks);
            }
        }
    }
}

void main() {
    uint index = gl_GlobalInvocationID.x;
    buildQuadMasks(int(index));
    if (index < VOXEL_FACE_TEXCOORD_COUNT) {
        voxel_faceTexcoords[index] = uvec2(0u);
        voxel_faceAlpha[index] = 0u;
        voxel_faceKeys[index] = 0u;
    }
    uint material = index >> 3u;
    if (material >= VOXEL_FACE_TEXCOORD_MATERIALS) return;
    uint flags = (index & 7u) == VOXEL_SHADOW_FLAGS_OCTANT ? voxel_shadowMaterialFlags(material) : 0u;
    if (material >= uint(textureSize(usam_pbrLUT2, 0).y)) {
        voxel_modelBounds[index] = uvec4(0u, 0u, 0u, flags);
        return;
    }
    uint octant = index & 7u;
    uint faceMask = 42u - (octant & 1u) - ((octant & 2u) << 1u) - ((octant & 4u) << 2u);
    uint model = texelFetch(usam_pbrLUT2, ivec2(faceMask, material), 0).x;
    if (model == 0u) {
        voxel_modelBounds[index] = uvec4(0u, 0u, 0u, flags);
        return;
    }
    bool axisAligned = (model & 0x80000000u) != 0u;

    ivec2 quad = ivec2(bitfieldExtract(model, 9, 11) * 2u, bitfieldExtract(model, 20, 5));
    uint count = bitfieldExtract(model, 25, 6);
    ModelBounds first = ModelBounds(vec3(1.0), vec3(0.0));
    ModelBounds second = first;
    ModelBounds third = first;
    ModelBounds fourth = first;
    for (uint i = 0u; i < count; ++i) {
        vec4 centerAxis = texelFetch(usam_blockModelQuads, quad, 0);
        vec4 normalYZHalfSize = texelFetch(usam_blockModelQuads, quad + ivec2(1, 0), 0);
        vec2 halfSize = normalYZHalfSize.zw;
        vec3 extent;
        if (axisAligned) {
            extent = axisAlignedExtent(centerAxis.w, halfSize);
        } else {
            vec3 normal = vec3(centerAxis.w, normalYZHalfSize.xy) * (255.0 / 126.0) - 1.0;
            vec3 axis = abs(normal.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
            vec3 u = cross(axis, normal);
            vec3 v = cross(normal, u);
            // The quad test projects onto orthogonal, unnormalized axes.
            extent = abs(u) * ((halfSize.x + 1e-6) / dot(u, u)) +
                abs(v) * ((halfSize.y + 1e-6) / dot(v, v));
        }
        ModelBounds quadBounds = ModelBounds(centerAxis.xyz - extent, centerAxis.xyz + extent);
        if (i < (count >> 2u)) {
            first = mergeBounds(first, quadBounds);
        } else if (i < (count >> 1u)) {
            second = mergeBounds(second, quadBounds);
        } else if (i < ((count * 3u) >> 2u)) {
            third = mergeBounds(third, quadBounds);
        } else {
            fourth = mergeBounds(fourth, quadBounds);
        }
        quad.x += 2;
    }

    ModelBounds leftHalf = mergeBounds(first, second);
    ModelBounds rightHalf = mergeBounds(third, fourth);
    ModelBounds whole = mergeBounds(leftHalf, rightHalf);
    uvec2 packedBounds = uvec2(packBounds(whole), 0u);
    if (count >= 6u) {
        // A split adds a second box test. Keep it only when the area-weighted quad count falls enough.
        float bestCost = 0.78 * halfSurfaceArea(whole) * float(count);
        for (uint split = 1u; split <= 3u; ++split) {
            ModelBounds left = leftHalf;
            ModelBounds right = rightHalf;
            if (split == 1u) {
                left = first;
                right = mergeBounds(second, rightHalf);
            } else if (split == 3u) {
                left = mergeBounds(leftHalf, third);
                right = fourth;
            }
            uint leftCount = (count * split) >> 2u;
            float cost = halfSurfaceArea(left) * float(leftCount) + halfSurfaceArea(right) * float(count - leftCount);
            if (cost < bestCost) {
                bestCost = cost;
                packedBounds = uvec2(packBounds(left) | (split << 30u), packBounds(right));
            }
        }
    }
    voxel_modelBounds[index] = uvec4(packedBounds, model, flags);
}
