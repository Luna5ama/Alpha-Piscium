#ifndef INCLUDE_techniques_temporal_Footprint_glsl
#define INCLUDE_techniques_temporal_Footprint_glsl a

// Positions are relative to the output pixel center, in output pixels.
struct TemporalFootprint {
    float coverage;
    vec2 firstMoment;
};

float temporal_cross(vec2 a, vec2 b) {
    return a.x * b.y - a.y * b.x;
}

vec2 temporal_pixelCorner(int index) {
    int x = index ^ (index >> 1);
    return vec2(x & 1, index >> 1) - 0.5;
}

// Integrate dot(normal, position) >= boundary over the unit pixel square.
// firstMoment is the integral of position, not the centroid. A constant
// background has zero moment, so color moment is contrast * firstMoment.
TemporalFootprint temporal_halfPlane(vec2 normal, float boundary) {
    float halfWidth = 0.5 * (abs(normal.x) + abs(normal.y));
    if (boundary >= halfWidth) return TemporalFootprint(0.0, vec2(0.0));
    if (boundary <= -halfWidth) return TemporalFootprint(1.0, vec2(0.0));

    float doubleArea = 0.0;
    vec2 momentSum = vec2(0.0);
    vec2 previousCorner = temporal_pixelCorner(3);
    float previousDistance = dot(previousCorner, normal) - boundary;
    vec2 firstVertex = vec2(0.0);
    vec2 lastVertex = vec2(0.0);
    int vertexCount = 0;

    for (int edge = 0; edge < 4; ++edge) {
        vec2 corner = temporal_pixelCorner(edge);
        float distance = dot(corner, normal) - boundary;
        bool inside = distance >= 0.0;
        if (inside != (previousDistance >= 0.0)) {
            float t = previousDistance / (previousDistance - distance);
            vec2 intersection = mix(previousCorner, corner, t);
            if (vertexCount == 0) firstVertex = intersection;
            float crossTerm = temporal_cross(lastVertex, intersection);
            doubleArea += crossTerm;
            momentSum += crossTerm * (lastVertex + intersection);
            lastVertex = intersection;
            ++vertexCount;
        }
        if (inside) {
            if (vertexCount == 0) firstVertex = corner;
            float crossTerm = temporal_cross(lastVertex, corner);
            doubleArea += crossTerm;
            momentSum += crossTerm * (lastVertex + corner);
            lastVertex = corner;
            ++vertexCount;
        }
        previousCorner = corner;
        previousDistance = distance;
    }

    float crossTerm = temporal_cross(lastVertex, firstVertex);
    doubleArea += crossTerm;
    momentSum += crossTerm * (lastVertex + firstVertex);
    return TemporalFootprint(clamp(0.5 * doubleArea, 0.0, 1.0), momentSum / 6.0);
}

TemporalFootprint temporal_strip(vec2 normal, vec2 boundaries) {
    TemporalFootprint entry = temporal_halfPlane(normal, boundaries.x);
    TemporalFootprint exit = temporal_halfPlane(normal, boundaries.y);
    return TemporalFootprint(max(0.0, entry.coverage - exit.coverage), entry.firstMoment - exit.firstMoment);
}

#endif
