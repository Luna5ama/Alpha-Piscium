#ifndef INCLUDE_techniques_temporal_History_glsl
#define INCLUDE_techniques_temporal_History_glsl a

#include "/Base.glsl"

struct TemporalState {
    vec2 relativeMoment;
    float confidence;
    float response;
    vec2 normal;
};

// Three surface flags and a signed six-bit contour offset occupy the low depth mantissa.
// A two-layer pixel stores the foreground depth, a mode bit and its miss count.
const uint TEMPORAL_CUTOUT_LAYER = 512u;
const uint TEMPORAL_DEPTH_FIELDS = 8191u;
float temporal_depth(uint packedDepth) {
    return uintBitsToFloat(packedDepth & ((packedDepth & TEMPORAL_CUTOUT_LAYER) != 0u ? ~TEMPORAL_DEPTH_FIELDS : ~1023u));
}

uint temporal_packDepth(float depth, bool cutout, bool reactive, bool skyOnlyHistory, float shapeMoment) {
    return (floatBitsToUint(depth) & ~1023u) | ((uint(int(round(clamp(shapeMoment * 8.0, -1.0, 1.0) * 31.0))) & 63u) << 3u) | uint(cutout) | (uint(reactive) << 1u) | (uint(skyOnlyHistory) << 2u);
}

float temporal_shapeMoment(uint packedDepth) {
    return float(bitfieldExtract(int(packedDepth), 3, 6)) / 248.0;
}

vec2 temporal_unpackRelativeMoment(uint code) {
    vec2 m = vec2(bitfieldExtract(int(code), 0, 6), bitfieldExtract(int(code), 6, 6));
    return m * abs(m) * (1.0 / 2048.0);
}

// For a linear field the first moment is slope/12. Bounding the two
// stored moment by mean/2 also covers the centroid of a positive step.
uint temporal_packState(vec2 relativeMoment, float confidence, float response, vec2 normal) {
    ivec2 m = ivec2(round(sign(relativeMoment) * min(sqrt(2048.0 * abs(relativeMoment)), vec2(31.0))));
    uint c = uint(round(clamp(confidence, 0.0, 1.0) * 31.0));
    int r = int(round(clamp(response, -1.0, 1.0) * 31.0));
    uint angle = uint(round(fract(atan(normal.y, normal.x) * (1.0 / 6.28318530718)) * 512.0));
    return (uint(m.x) & 63u) | ((uint(m.y) & 63u) << 6u) | (c << 12u)
        | ((uint(r) & 63u) << 17u) | ((angle & 511u) << 23u);
}

TemporalState temporal_unpackState(uint code) {
    vec2 moment = temporal_unpackRelativeMoment(code);
    float confidence = float(bitfieldExtract(code, 12, 5)) * (1.0 / 31.0);
    float response = float(bitfieldExtract(int(code), 17, 6)) * (1.0 / 31.0);
    float angle = float(code >> 23u) * (6.28318530718 / 512.0);
    return TemporalState(moment, confidence, response, vec2(cos(angle), sin(angle)));
}

// At resolve, the frame's parity selects the write tile. Passes before
// resolve use the opposite tile, and passes after it use the current tile.
bool temporal_evenFrame() {
    return (frameCounter & 1) == 0;
}

vec4 temporal_previousColor(ivec2 pixel) {
    if (temporal_evenFrame()) return history_temporalColorOdd_fetch(pixel);
    return history_temporalColorEven_fetch(pixel);
}

vec4 temporal_previousColor(vec2 uv) {
    if (temporal_evenFrame()) return history_temporalColorOdd_sample(uv);
    return history_temporalColorEven_sample(uv);
}

vec4 temporal_currentColor(ivec2 pixel) {
    if (temporal_evenFrame()) return history_temporalColorEven_fetch(pixel);
    return history_temporalColorOdd_fetch(pixel);
}

uvec2 temporal_previousState(ivec2 pixel) {
    if (temporal_evenFrame()) return history_temporalStateOdd_fetch(pixel).rg;
    return history_temporalStateEven_fetch(pixel).rg;
}

uvec2 temporal_currentState(ivec2 pixel) {
    if (temporal_evenFrame()) return history_temporalStateEven_fetch(pixel).rg;
    return history_temporalStateOdd_fetch(pixel).rg;
}

vec4 temporal_previousEdge(ivec2 pixel) {
    if (temporal_evenFrame()) return history_temporalEdgeOdd_fetch(pixel);
    return history_temporalEdgeEven_fetch(pixel);
}

vec4 temporal_currentEdge(ivec2 pixel) {
    if (temporal_evenFrame()) return history_temporalEdgeEven_fetch(pixel);
    return history_temporalEdgeOdd_fetch(pixel);
}

#endif
