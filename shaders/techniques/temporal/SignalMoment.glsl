#ifndef INCLUDE_techniques_temporal_SignalMoment_glsl
#define INCLUDE_techniques_temporal_SignalMoment_glsl a

// All coordinates below are relative to pixel centers in output-pixel units.
struct TemporalOverlap {
    float area;
    vec2 center;
    vec3 covariance; // xx, xy, yy around the intersection centroid
};

TemporalOverlap temporal_boxOverlap(vec2 oldCenter, vec2 inverseScale) {
    vec2 halfSize = 0.5 * inverseScale;
    vec2 lo = max(oldCenter - halfSize, vec2(-0.5));
    vec2 hi = min(oldCenter + halfSize, vec2(0.5));
    vec2 size = max(hi - lo, 0.0);
    return TemporalOverlap(size.x * size.y, 0.5 * (lo + hi), vec3(size.x * size.x, 0.0, size.y * size.y) / 12.0);
}

// Integrate the vertical strips below a clipped polygon edge. Two Gauss
// points integrate all six area moments exactly on each linear segment.
// Counterclockwise edges contribute with -dx; vertical edges contribute zero.
void temporal_integrateStrip(vec2 start, vec2 end, inout float area, inout vec2 first, inout vec3 second) {
    vec2 mid = 0.5 * (start + end);
    vec2 radius = (end - start) * 0.288675134595;
    vec2 p = mid - radius, q = mid + radius;
    vec2 weight = (0.5 * (start.x - end.x)) * vec2(p.y, q.y);
    area += weight.x + weight.y;
    first += weight.x * p * vec2(1.0, 0.5) + weight.y * q * vec2(1.0, 0.5);
    second += (weight.x * p.xxy * p.xyy + weight.y * q.xxy * q.xyy) * vec3(1.0, 0.5, 1.0 / 3.0);
}

TemporalOverlap temporal_affineOverlap(vec2 oldCenter, mat2 oldToNew) {
    vec2 radius = 0.5 * (abs(oldToNew[0]) + abs(oldToNew[1]));
    vec2 lo = max(oldCenter - radius, vec2(-0.5));
    vec2 hi = min(oldCenter + radius, vec2(0.5));
    if (any(lessThanEqual(hi, lo))) return TemporalOverlap(0.0, vec2(0.0), vec3(0.0));
    vec2 origin = vec2(0.5 * (lo.x + hi.x), lo.y);
    float height = hi.y - lo.y;
    float area = 0.0;
    vec2 first = vec2(0.0);
    vec3 second = vec3(0.0);
    for (int edge = 0; edge < 4; ++edge) {
        vec2 a = oldCenter + oldToNew * temporal_pixelCorner(edge);
        vec2 b = oldCenter + oldToNew * temporal_pixelCorner((edge + 1) & 3);
        float dx = b.x - a.x;
        if (abs(dx) < 1e-8) continue;
        vec2 slab = clamp((vec2(lo.x, hi.x) - a.x) / dx, 0.0, 1.0);
        vec2 p = mix(a, b, min(slab.x, slab.y)) - origin;
        vec2 q = mix(a, b, max(slab.x, slab.y)) - origin;
        float lower = min(p.y, q.y), upper = max(p.y, q.y);
        if (upper <= 0.0 || p.x == q.x) continue;
        if (lower >= height) {
            temporal_integrateStrip(vec2(p.x, height), vec2(q.x, height), area, first, second);
        } else {
            vec2 d = q - p;
            vec2 insideStart = p, insideEnd = q;
            if (lower < 0.0) {
                vec2 crossAt = vec2(p.x - (p.y / d.y) * d.x, 0.0);
                if (p.y < 0.0) insideStart = crossAt; else insideEnd = crossAt;
            }
            if (upper > height) {
                vec2 crossAt = vec2(p.x + ((height - p.y) / d.y) * d.x, height);
                if (p.y > height) {
                    temporal_integrateStrip(vec2(p.x, height), crossAt, area, first, second);
                    insideStart = crossAt;
                } else {
                    temporal_integrateStrip(crossAt, vec2(q.x, height), area, first, second);
                    insideEnd = crossAt;
                }
            }
            temporal_integrateStrip(insideStart, insideEnd, area, first, second);
        }
    }
    if (area <= 1e-8) return TemporalOverlap(0.0, vec2(0.0), vec3(0.0));
    vec2 center = first / area;
    return TemporalOverlap(area, center + origin, second / area - center.xxy * center.xyy);
}

float temporal_signal(vec3 color) {
    return dot(color, vec3(0.25, 0.5, 0.25));
}

// Weighted least squares at the actual observed positions. In a rank-one
// footprint, the observations update only the supported direction.
vec2 temporal_fitSlope(vec3 covariance, vec2 colorCovariance, vec2 prior) {
    float trace = covariance.x + covariance.z;
    float det = covariance.x * covariance.z - covariance.y * covariance.y;
    if (trace <= 1e-6) return prior;
    mat2 matrix = mat2(covariance.xy, covariance.yz);
    vec2 residual = colorCovariance - matrix * prior;
    if (det > 1e-5 * trace * trace) {
        return prior + mat2(covariance.z, -covariance.y, -covariance.y, covariance.x) * residual / det;
    }
    return prior + matrix * residual / (trace * trace);
}

#endif
