/*
    Every numbered pass costs a full pipeline barrier, which exceeds the work in the small bloom levels.
    One work group walks the levels below BLOOM_TAIL_LEVEL down and back up with the filters of Bloom.comp.glsl.
*/
#include "/Base.glsl"

#define BLOOM_TAIL_LEVEL 4

layout(local_size_x = 32, local_size_y = 32) in;
const ivec3 workGroups = ivec3(1, 1, 1);

layout(rgba16f) uniform coherent image2D uimg_rgba16f;

// Bilinear fetch in tile texel units. The sampler may not observe writes of this dispatch.
vec4 bloomTail_sample(vec2 pos) {
    pos = clamp(pos, vec2(0.5), uval_mainImageSize - 0.5) - 0.5;
    ivec2 base = ivec2(pos);
    vec2 weight = pos - vec2(base);
    vec4 top = mix(transient_bloom_load(base), transient_bloom_load(base + ivec2(1, 0)), weight.x);
    vec4 bottom = mix(transient_bloom_load(base + ivec2(0, 1)), transient_bloom_load(base + ivec2(1, 1)), weight.x);
    return mix(top, bottom, weight.y);
}

vec4 bloomTail_sampleDown(vec2 pos, vec4 bounds, bool firstLevel) {
    pos = clamp(pos, bounds.xy, bounds.zw);
    vec4 value = firstLevel ? transient_bloom_sample(pos * uval_mainImageSizeRcp) : bloomTail_sample(pos);
    return max(value, 0.0);
}

vec4 bloomTail_down(ivec2 texelPos, ivec4 inputTile, bool firstLevel) {
    vec4 bounds = vec4(inputTile.xy, inputTile.xy + inputTile.zw);
    vec2 center = vec2(texelPos * 2 + 1 + inputTile.xy);
    vec4 result = vec4(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float weight = x == 0 && y == 0 ? 0.125 : x == 0 || y == 0 ? 0.0625 : 0.03125;
            result += bloomTail_sampleDown(center + 2.0 * vec2(x, y), bounds, firstLevel) * weight;
        }
    }
    for (int i = 0; i < 4; ++i) {
        vec2 offset = vec2(i & 1, i >> 1) * 2.0 - 1.0;
        result += bloomTail_sampleDown(center + offset, bounds, firstLevel) * 0.125;
    }
    return result;
}

vec4 bloomTail_up(ivec2 texelPos, ivec4 inputTile) {
    vec4 bounds = vec4(inputTile.xy, inputTile.xy + inputTile.zw) + vec4(0.5, 0.5, -0.5, -0.5);
    vec4 result = vec4(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float weight = float((2 - abs(x)) * (2 - abs(y))) * 0.0625;
            vec2 pos = (vec2(texelPos + ivec2(x, y)) + 0.5) * 0.5 + vec2(inputTile.xy);
            result += bloomTail_sample(clamp(pos, bounds.xy, bounds.zw)) * weight;
        }
    }
    return result;
}

void main() {
    for (int level = BLOOM_TAIL_LEVEL + 1; level <= SETTING_BLOOM_PASS; ++level) {
        ivec4 inputTile = global_mipmapTileCeilPadded[level - 1];
        ivec4 outputTile = global_mipmapTileCeilPadded[level];
        int count = outputTile.z * outputTile.w;
        for (int index = int(gl_LocalInvocationIndex); index < count; index += 1024) {
            ivec2 texelPos = ivec2(index % outputTile.z, index / outputTile.z);
            transient_bloom_store(texelPos + outputTile.xy, bloomTail_down(texelPos, inputTile, level == BLOOM_TAIL_LEVEL + 1));
        }
        memoryBarrierImage();
        barrier();
    }
    // The standalone upsample passes continue from level BLOOM_TAIL_LEVEL + 2.
    for (int level = SETTING_BLOOM_PASS; level > BLOOM_TAIL_LEVEL + 2; --level) {
        ivec4 inputTile = global_mipmapTileCeilPadded[level];
        ivec4 outputTile = global_mipmapTileCeilPadded[level - 1];
        int count = outputTile.z * outputTile.w;
        for (int index = int(gl_LocalInvocationIndex); index < count; index += 1024) {
            ivec2 texelPos = ivec2(index % outputTile.z, index / outputTile.z);
            ivec2 outputPos = texelPos + outputTile.xy;
            transient_bloom_store(outputPos, transient_bloom_load(outputPos) + bloomTail_up(texelPos, inputTile));
        }
        memoryBarrierImage();
        barrier();
    }
}
