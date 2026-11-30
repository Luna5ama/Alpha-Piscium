#ifndef INCLUDE_techniques_temporal_Coverage_glsl
#define INCLUDE_techniques_temporal_Coverage_glsl a

#include "Footprint.glsl"

// Boundaries constrain which side each observed point can belong to.
struct TemporalContour {
    vec2 normal;
    float backgroundBoundary;
    float foregroundBoundary;
};

TemporalContour temporal_makeContour(vec2 normal) {
    return TemporalContour(normal, -1e10, 1e10);
}

void temporal_observe(inout TemporalContour contour, vec2 position, bool foreground) {
    float projection = dot(contour.normal, position);
    if (foreground) {
        contour.foregroundBoundary = min(contour.foregroundBoundary, projection);
    } else {
        contour.backgroundBoundary = max(contour.backgroundBoundary, projection);
    }
}

bool temporal_contourValid(TemporalContour contour) {
    return contour.foregroundBoundary > contour.backgroundBoundary;
}

// Two-point Gauss quadrature over the feasible boundary interval. This
// preserves the expected coverage for axial edges and piecewise cubic
// position moments when both boundaries lie in the same pixel segment.
TemporalFootprint temporal_contourFootprint(TemporalContour contour) {
    const float gaussOffset = 0.288675134595;
    float middle = 0.5 * (contour.backgroundBoundary + contour.foregroundBoundary);
    float offset = gaussOffset * (contour.foregroundBoundary - contour.backgroundBoundary);
    TemporalFootprint lower = temporal_halfPlane(contour.normal, middle - offset);
    TemporalFootprint upper = temporal_halfPlane(contour.normal, middle + offset);
    return TemporalFootprint(
        0.5 * (lower.coverage + upper.coverage),
        0.5 * (lower.firstMoment + upper.firstMoment)
    );
}

TemporalFootprint temporal_stripFootprint(vec2 normal, vec2 entryInterval, vec2 exitInterval) {
    const float gaussOffset = 0.288675134595;
    vec2 boundaries = 0.5 * vec2(entryInterval.x + entryInterval.y, exitInterval.x + exitInterval.y);
    vec2 offset = gaussOffset * vec2(entryInterval.y - entryInterval.x, exitInterval.y - exitInterval.x);
    TemporalFootprint a = temporal_strip(normal, boundaries - offset);
    TemporalFootprint b = temporal_strip(normal, boundaries + offset);
    return TemporalFootprint(0.5 * (a.coverage + b.coverage), 0.5 * (a.firstMoment + b.firstMoment));
}

float temporal_boundaryForCoverage(vec2 normal, float coverage) {
    vec2 magnitude = abs(normal);
    float major = max(magnitude.x, magnitude.y);
    float minor = min(magnitude.x, magnitude.y);
    float tail = min(coverage, 1.0 - coverage);
    float threshold = major * (0.5 - tail);
    if (2.0 * major * tail < minor) {
        threshold = 0.5 * (major + minor) - sqrt(2.0 * major * minor * tail);
    }
    return coverage < 0.5 ? threshold : -threshold;
}

float temporal_halfPlaneCoverage(vec2 normal, float boundary) {
    vec2 magnitude = abs(normal);
    float major = max(magnitude.x, magnitude.y);
    float minor = min(magnitude.x, magnitude.y);
    float distance = abs(boundary);
    float halfWidth = 0.5 * (major + minor);
    float tail = 0.0;
    if (distance < halfWidth) {
        float tip = halfWidth - distance;
        tail = distance <= 0.5 * (major - minor)
            ? 0.5 - distance / major : tip * tip / (2.0 * major * minor);
    }
    return boundary < 0.0 ? 1.0 - tail : tail;
}

float temporal_stripHalfWidth(vec2 normal, float center, float coverage) {
    float lower = 0.0;
    float upper = 0.5 * (abs(normal.x) + abs(normal.y)) + abs(center);
    for (int step = 0; step < 6; ++step) {
        float width = 0.5 * (lower + upper);
        float estimate = temporal_halfPlaneCoverage(normal, center - width)
            - temporal_halfPlaneCoverage(normal, center + width);
        if (estimate < coverage) lower = width;
        else upper = width;
    }
    return 0.5 * (lower + upper);
}

// Three signed 9-bit mantissas and a shared 5-bit exponent. The color
// transport is only for the display pass. Full precision stays in history.
uint temporal_packContrast(vec3 rgb) {
    float maxMagnitude = min(max(max(abs(rgb.r), abs(rgb.g)), abs(rgb.b)), 65504.0);
    if (maxMagnitude == 0.0) return 0u;
    int exponent = int(clamp(ceil(log2(maxMagnitude * (1.0 / 255.0))), -23.0, 8.0));
    ivec3 mantissa = ivec3(round(clamp(rgb * exp2(float(-exponent)), -255.0, 255.0)));
    uvec3 fields = uvec3(mantissa) & 511u;
    return fields.x | (fields.y << 9u) | (fields.z << 18u) | (uint(exponent + 23) << 27u);
}

vec3 temporal_unpackContrast(uint encoded) {
    ivec3 mantissa = ivec3(
        bitfieldExtract(int(encoded), 0, 9),
        bitfieldExtract(int(encoded), 9, 9),
        bitfieldExtract(int(encoded), 18, 9)
    );
    int exponent = int(encoded >> 27u) - 23;
    return vec3(mantissa) * exp2(float(exponent));
}

#endif
