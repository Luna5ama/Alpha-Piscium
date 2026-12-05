#include "/util/Colors.glsl"
#include "/util/Coords.glsl"
#include "/util/GBufferData.glsl"
#include "/util/MaterialIDConst.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
const vec2 workGroupsRender = vec2(1.0, 1.0);

layout(rgba16f) uniform writeonly image2D uimg_main;

#ifdef SETTING_TAA
#include "/techniques/temporal/Coverage.glsl"
#include "/techniques/temporal/CoveredRadiance.glsl"
#include "/techniques/temporal/History.glsl"
#include "/techniques/temporal/SignalMoment.glsl"
#include "/util/Dither.glsl"

layout(rgba16f) uniform writeonly image2D uimg_rgba16f;
layout(rg32ui) uniform writeonly uimage2D uimg_rg32ui;
layout(r32ui) uniform writeonly uimage2D uimg_r32ui;

struct TemporalSample {
    vec3 color;
    vec2 position;
    float luminance;
};

TemporalSample temporal_sample(ivec2 pixel, vec2 renderQuery, vec2 renderToOutput) {
    pixel = clamp(pixel, ivec2(0), uval_renderImageSizeI - 1);
    vec3 color = texelFetch(usam_main, pixel, 0).rgb;
    bool finite = !any(isnan(color)) && !any(isinf(color));
    color = finite ? clamp(color, 0.0, FP16_MAX) : vec3(0.0);
    float luminance = colors_colorspaces_luma(COLORS_WORKING_COLORSPACE, color);
    return TemporalSample(color, (vec2(pixel) - renderQuery) * renderToOutput, finite ? luminance / (1.0 + luminance) : -1.0);
}

TemporalFootprint temporal_fitStrip(ivec2 center, vec2 renderQuery, vec2 renderToOutput,
    float cut, vec2 foregroundCenter, vec3 foregroundSecondMoment, out vec2 normal) {
    normal = vec2(1.0, 0.0);
    vec3 covariance = foregroundSecondMoment - foregroundCenter.xxy * foregroundCenter.xyy;
    float anisotropy = length(vec2(covariance.x - covariance.z, 2.0 * covariance.y));
    if (anisotropy <= 0.75 * (covariance.x + covariance.z)) return TemporalFootprint(0.0, vec2(0.0));
    float angle = 0.5 * atan(2.0 * covariance.y, covariance.x - covariance.z);
    normal = vec2(-sin(angle), cos(angle));
    vec2 foregroundRange = vec2(1e10, -1e10);

    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            TemporalSample observation = temporal_sample(center + ivec2(x, y), renderQuery, renderToOutput);
            if (observation.luminance < cut) continue;
            float projection = dot(normal, observation.position);
            foregroundRange = vec2(min(foregroundRange.x, projection), max(foregroundRange.y, projection));
        }
    }

    vec2 backgroundBoundary = vec2(-1e10, 1e10);
    bool conflict = false;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            TemporalSample observation = temporal_sample(center + ivec2(x, y), renderQuery, renderToOutput);
            if (observation.luminance >= cut) continue;
            float projection = dot(normal, observation.position);
            if (projection < foregroundRange.x - 0.01) {
                backgroundBoundary.x = max(backgroundBoundary.x, projection);
            } else if (projection > foregroundRange.y + 0.01) {
                backgroundBoundary.y = min(backgroundBoundary.y, projection);
            } else {
                conflict = true;
            }
        }
    }
    if (conflict || backgroundBoundary.x < -1e9 || backgroundBoundary.y > 1e9) return TemporalFootprint(0.0, vec2(0.0));
    return temporal_stripFootprint(normal, vec2(backgroundBoundary.x, foregroundRange.x),
        vec2(foregroundRange.y, backgroundBoundary.y));
}

bool temporal_sameSurface(float current, float previous) {
    if (current <= -65535.0 || previous <= -65535.0) return current <= -65535.0 && previous <= -65535.0;
    return previous < 0.0 && abs(current - previous) <= max(0.04, -0.025 * current);
}

bool temporal_sharedCutoutPlane(ivec2 center, float depth) {
    // Reciprocal view depth is affine across one projected plane.
    ivec2 last = uval_renderImageSizeI - 1;
    ivec2 stepDir = ivec2(center.x < last.x ? 1 : -1, center.y < last.y ? 1 : -1);
    ivec2 px = clamp(center + ivec2(stepDir.x, 0), ivec2(0), last);
    ivec2 py = clamp(center + ivec2(0, stepDir.y), ivec2(0), last);
    vec2 slope = (depth / vec2(texelFetch(usam_gbufferSolidViewZ, px, 0).r,
                               texelFetch(usam_gbufferSolidViewZ, py, 0).r) - 1.0) * vec2(stepDir);
    float tolerance = max(0.0001, abs(depth) * 0.0005);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 tap = clamp(center + ivec2(x, y), ivec2(0), last);
            float z = texelFetch(usam_gbufferSolidViewZ, tap, 0).r;
            if (abs(z * (1.0 + dot(slope, vec2(tap - center))) - depth) > tolerance) return false;
        }
    }
    return true;
}

bool temporal_stalkPresent(ivec2 center, float depth) {
    // A thin distant stem may miss a column for several phases. Search
    // a narrow band extending along each axis for a fresh depth match.
    int reach = depth < -32.0 ? 12 : 3;
    for (int axis = 0; axis < 4; ++axis) {
        ivec2 dir = axis < 2 ? ivec2(axis * 2 - 1, 0) : ivec2(0, (axis - 2) * 2 - 1);
        for (int distance = 3; distance <= reach; distance *= 2) {
            int halfWidth = reach > 3 ? 1 : 0;
            for (int lateral = -halfWidth; lateral <= halfWidth; ++lateral) {
                ivec2 p = clamp(center + distance * dir + lateral * dir.yx, ivec2(0), uval_renderImageSizeI - 1);
                float z = texelFetch(usam_gbufferSolidViewZ, p, 0).r;
                if (!temporal_sameSurface(z, depth)) continue;
                uint bits = texelFetch(usam_gbufferSolidData2, p, 0).r;
                if (bitfieldExtract(bits, GBUFFER_TERRAIN_CUTOUT_BIT, 1) != 0u) return true;
            }
        }
    }
    return false;
}

vec4 temporal_project(vec2 uv, float depth, bool hand, out float previousDepth) {
    vec3 view = coords_toViewCoord(uv, depth <= -65535.0 ? -1.0 : depth, global_camProjInverse);
    if (depth <= -65535.0) {
        vec3 world = mat3(gbufferModelViewInverse) * view;
        view = mat3(gbufferPrevModelView) * world;
        previousDepth = depth;
        return global_prevCamProj * vec4(view, 0.0);
    }
    vec4 previousView = coord_viewCurrToPrev(vec4(view, 1.0), hand);
    previousDepth = previousView.z;
    return global_prevCamProj * previousView;
}

vec2 temporal_projectedUV(vec4 clip) {
    return clip.xy / clip.w * 0.5 + 0.5;
}

bool temporal_projectedValid(vec4 clip) {
    return clip.w > 0.0 && all(lessThan(abs(clip.xy), clip.ww));
}

// Map one output-pixel footprint through the local geometry plane. For the
// sky only its direction rotates. Small Jacobian changes use the box integral.
vec2 temporal_projectOnPlane(vec2 uv, vec3 normal, float plane, float depth, bool hand, out float previousZ) {
    if (depth > -65535.0) {
        vec3 ray = coords_toViewCoord(uv, -1.0, global_camProjInverse);
        float denominator = dot(normal, ray);
        float distance = abs(denominator) > 1e-6 ? plane / denominator : -depth;
        if (distance > 0.0) depth = -distance;
    }
    vec4 clip = temporal_project(uv, depth, hand, previousZ);
    return clip.w > 0.0 ? temporal_projectedUV(clip) : vec2(-1.0);
}

vec4 temporal_motionHistory(vec2 uv, mat2 newToOld, float depth, bool reactive, bool mixedSky, bool compensate,
    inout ivec2 pixel, out uvec2 state, out vec2 signalMoment) {
    vec2 query = uv * uval_mainImageSize - 0.5;
    bool axial = max(abs(newToOld[0].y), abs(newToOld[1].x)) < 0.005;
    if (axial) newToOld = mat2(newToOld[0].x, 0.0, 0.0, newToOld[1].y);
    vec2 fraction = fract(query);
    vec2 extent = 0.5 * (abs(newToOld[0]) + abs(newToOld[1]));
    state = uvec2(0u);
    signalMoment = vec2(0.0);
    if (!(determinant(newToOld) > 0.01) || any(greaterThan(extent, vec2(2.0)))) return vec4(0.0);
    mat2 oldToNew = inverse(newToOld);
    ivec2 first = max(ivec2(floor(query - extent + 0.5)), ivec2(0));
    ivec2 last = min(ivec2(ceil(query + extent + 0.5)) - 1, uval_mainImageSizeI - 1);
    vec4 sum = vec4(0.0);
    vec2 firstMoment = vec2(0.0), centerSum = vec2(0.0);
    float mass = 0.0, strongest = 0.0;
    for (int y = first.y; y <= last.y; ++y) {
        for (int x = first.x; x <= last.x; ++x) {
            ivec2 tap = ivec2(x, y);
            uvec2 sampleState = temporal_previousState(tap);
            float oldDepth = temporal_depth(sampleState.x);
            bool mixedBackground = mixedSky && oldDepth <= -65535.0 && (sampleState.x & 5u) == 1u;
            if (((sampleState.x & 2u) != 0u) != reactive || !(mixedBackground || temporal_sameSurface(depth, oldDepth))) continue;
            vec2 tapCenter = vec2(tap) - query;
            vec2 center = oldToNew * tapCenter;
            TemporalOverlap piece;
            if (axial) piece = temporal_boxOverlap(center, vec2(oldToNew[0].x, oldToNew[1].y));
            else piece = temporal_affineOverlap(center, oldToNew);
            if (piece.area <= 1e-6) continue;
            vec4 color = temporal_previousColor(tap);
            if (color.a <= 0.0 || any(isnan(color)) || any(isinf(color))) continue;
            vec2 relativeSlope = 12.0 * temporal_unpackRelativeMoment(sampleState.y);
            // Constrain the linear approximation when evaluating it; a step can
            // have a valid stored centroid outside the range of a positive ramp.
            relativeSlope /= max(1.0, 0.5 * dot(abs(relativeSlope), vec2(1.0)));
            vec2 localCenter = newToOld * piece.center - tapCenter;
            vec3 partial = color.rgb * max(1.0 + dot(relativeSlope, localCenter), 0.0);
            if (compensate && (sampleState.x & 1u) == 0u) {
                float centerSignal = temporal_signal(color.rgb);
                float spread = 0.0;
                float correction = 0.0;
                for (int axis = 0; axis < 2; ++axis) {
                    float phaseWeight = fraction[axis] * (1.0 - fraction[axis]);
                    if (phaseWeight < 0.005) continue;
                    ivec2 direction = axis == 0 ? ivec2(1, 0) : ivec2(0, 1);
                    ivec2 low = max(tap - direction, ivec2(0));
                    ivec2 high = min(tap + direction, uval_mainImageSizeI - 1);
                    uvec2 lowState = temporal_previousState(low), highState = temporal_previousState(high);
                    if (((lowState.x | highState.x) & 3u) != 0u
                        || !temporal_sameSurface(depth, temporal_depth(lowState.x))
                        || !temporal_sameSurface(depth, temporal_depth(highState.x))) continue;
                    vec4 lowColor = temporal_previousColor(low), highColor = temporal_previousColor(high);
                    if (!(lowColor.a > 0.0 && highColor.a > 0.0)) continue;
                    float left = temporal_signal(lowColor.rgb), right = temporal_signal(highColor.rgb);
                    float leftSlope = 12.0 * temporal_unpackRelativeMoment(lowState.y)[axis] * left;
                    float rightSlope = 12.0 * temporal_unpackRelativeMoment(highState.y)[axis] * right;
                    // Estimate the round-trip filtering error for this fractional
                    // translation. The stored slopes already transport part of it.
                    float curvature = (right - centerSignal) - (centerSignal - left);
                    correction -= 0.5 * phaseWeight * (curvature - 0.5 * (rightSlope - leftSlope));
                    spread = max(spread, max(abs(left - centerSignal), abs(right - centerSignal)));
                }
                float limited = 0.6 * clamp(correction, -0.3 * spread, 0.3 * spread);
                partial *= max(0.0, 1.0 + limited / max(temporal_signal(partial), 1e-5));
            }
            vec2 slope = (relativeSlope * newToOld) * temporal_signal(color.rgb);
            mat2 covariance = mat2(piece.covariance.xy, piece.covariance.yz);
            firstMoment += piece.area * (piece.center * temporal_signal(partial) + covariance * slope);
            centerSum += piece.area * piece.center;
            sum += piece.area * vec4(partial, color.a);
            mass += piece.area;
            if (piece.area > strongest) {
                strongest = piece.area;
                pixel = tap;
                state = sampleState;
            }
        }
    }
    if (mass < 0.0625) return vec4(0.0);
    vec3 mean = sum.rgb / mass;
    signalMoment = (firstMoment - centerSum * temporal_signal(mean)) / mass;
    return vec4(mean, sum.a);
}

vec3 temporal_predictPoint(vec2 previousUV, ivec2 pixel, uvec2 state) {
    vec2 position = previousUV * uval_mainImageSize - vec2(pixel) - 0.5;
    vec3 mean = temporal_previousColor(pixel).rgb;
    vec2 slope = 12.0 * temporal_unpackRelativeMoment(state.y);
    slope /= max(1.0, 0.5 * dot(abs(slope), vec2(1.0)));
    return mean * (1.0 + dot(slope, position));
}

void temporal_storeHistory(ivec2 pixel, vec4 color, vec4 edge, uint depth, vec2 moment, float confidence, float response, vec2 normal, uint observedRay) {
    uint packedState = temporal_packState(moment, confidence, response, normal);
    uvec4 state = uvec4(depth, packedState, 0u, 0u);
    if (temporal_evenFrame()) {
        history_temporalColorEven_store(pixel, color);
        history_temporalEdgeEven_store(pixel, edge);
        history_temporalStateEven_store(pixel, state);
    } else {
        history_temporalColorOdd_store(pixel, color);
        history_temporalEdgeOdd_store(pixel, edge);
        history_temporalStateOdd_store(pixel, state);
    }
    transient_temporalObservation_store(pixel, uvec4(observedRay));
}

TemporalFootprint temporal_missedStrip(ivec2 center, vec2 query, vec2 renderToOutput,
    TemporalState previous, float coverage, float shapeMoment, vec2 previousOffset) {
    float previousCenter = shapeMoment / coverage;
    float width = temporal_stripHalfWidth(previous.normal, previousCenter, coverage);
    float currentCenter = previousCenter - dot(previous.normal, previousOffset);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 samplePosition = (vec2(center + ivec2(x, y)) - query) * renderToOutput;
            if (abs(dot(previous.normal, samplePosition) - currentCenter) <= width + 0.06) {
                return TemporalFootprint(0.0, vec2(0.0));
            }
        }
    }
    return temporal_strip(previous.normal, currentCenter + vec2(-width, width));
}

// Columns are old halves and rows are new halves. Each new half has unit area.
mat2 temporal_halfOverlap(float offset) {
    float t = 2.0 * offset;
    float center = max(1.0 - abs(t), 0.0);
    return mat2(center, max(1.0 - abs(t + 1.0), 0.0),
        max(1.0 - abs(t - 1.0), 0.0), center);
}

// Intersect two old half-texels with the shifted pair. Near a monotone
// edge the occupied fraction touches the higher-coverage side of each
// half. This preserves the integral of both source halves during motion.
vec2 temporal_moveEdgeRow(vec2 level, float shift) {
    vec2 start = vec2(0.0, 1.0);
    if (level.y > level.x) start += 1.0 - level;
    vec2 end = start + level;
    vec2 split = clamp(vec2(1.0 + shift), start, end);
    return vec2(dot(split - clamp(vec2(shift), start, end), vec2(1.0)),
        dot(clamp(vec2(2.0 + shift), start, end) - split, vec2(1.0)));
}

// Three parallel rows (or columns) that repeat the same binary edge
// bracket it between the outer and middle rays. A pixel wholly beyond
// that bracket is visible even on a phase with no ray of its own.
vec2 temporal_silhouetteInterval(uint mask, int count, vec2 offset, vec2 scale) {
    bool sparseForeground = count == 3;
    uint side = sparseForeground ? mask : (511u ^ mask);
    bool vertical = side == 73u || side == 292u;
    if (!vertical && side != 7u && side != 448u) return vec2(0.0, 1.0);
    float direction = side == 73u || side == 7u ? -1.0 : 1.0;
    float spacing = vertical ? scale.x : scale.y;
    float middle = direction * (vertical ? offset.x : offset.y) * spacing;
    vec2 sparse = clamp(vec2(0.5 - middle - spacing, 0.5 - middle), 0.0, 1.0);
    return sparseForeground ? sparse : 1.0 - sparse.yx;
}

void main() {
    ivec2 outputPixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(outputPixel, uval_mainImageSizeI))) return;

    vec2 outputUV = (vec2(outputPixel) + 0.5) * uval_mainImageSizeRcp;
    vec2 renderQuery = outputUV * uval_renderImageSize + uval_taaJitter - 0.5;
    vec2 renderToOutput = uval_mainImageSize * uval_renderImageSizeRcp;
    ivec2 center = clamp(ivec2(floor(renderQuery + 0.5)), ivec2(0), uval_renderImageSizeI - 1);

    float depth = texelFetch(usam_gbufferSolidViewZ, center, 0).r;
    GBufferData material = gbufferData_init();
    gbufferData2_unpack(texelFetch(usam_gbufferSolidData2, center, 0), material);
    float expectedDepth;
    vec4 previousClip = temporal_project(outputUV, depth, material.isHand, expectedDepth);
    vec2 previousUV = temporal_projectedValid(previousClip) ? temporal_projectedUV(previousClip) : vec2(-1.0);
    ivec2 previousPixel = clamp(ivec2(previousUV * uval_mainImageSize), ivec2(0), uval_mainImageSizeI - 1);
    // Translation leaves a sky ray's UV unchanged while foreground can uncover it.
    bool stationary = previousUV.x >= 0.0 && all(lessThan(abs(uval_cameraDelta), vec3(1e-5)))
        && all(lessThan(abs(previousUV - outputUV) * uval_mainImageSize, vec2(0.005)));
    // When a cutout is silhouetted against sky, the nearest jittered depth
    // can alternate between the two layers of one output pixel.
    ivec2 anchor = center;
    float anchorDepth = depth;
    bool mixedSky = false;
    if (!stationary && previousUV.x >= 0.0 && !material.temporalReactive && !material.isHand
        && (depth <= -65535.0 || material.terrainCutout)) {
        ivec2 origin = ivec2(floor(renderQuery));
        float closest = 1e10;
        bool sawSky = false;
        bool allSky = true;
        bool layersOnly = true;
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                ivec2 tap = clamp(origin + ivec2(x, y), ivec2(0), uval_renderImageSizeI - 1);
                float tapDepth = texelFetch(usam_gbufferSolidViewZ, tap, 0).r;
                sawSky = sawSky || tapDepth <= -65535.0;
                if (tapDepth <= -65535.0) continue;
                allSky = false;
                uint data = texelFetch(usam_gbufferSolidData2, tap, 0).r;
                if (bitfieldExtract(data, GBUFFER_TERRAIN_CUTOUT_BIT, 1) == 0u || (data & ((1u << 24u) | (1u << 27u))) != 0u) {
                    layersOnly = false;
                    continue;
                }
                vec2 offset = vec2(tap) - renderQuery;
                float distanceSquared = dot(offset, offset);
                if (distanceSquared < closest) {
                    closest = distanceSquared;
                    anchor = tap;
                    anchorDepth = tapDepth;
                }
            }
        }
        if (layersOnly && sawSky && closest < 1e10) {
            float unusedDepth;
            vec4 fg = temporal_project(outputUV, anchorDepth, false, unusedDepth);
            vec4 bg = temporal_project(outputUV, -65536.0, false, unusedDepth);
            mixedSky = temporal_projectedValid(fg) && temporal_projectedValid(bg)
                && length((temporal_projectedUV(fg) - temporal_projectedUV(bg)) * uval_mainImageSize) < 2.5;
        }
        // A phase may miss the stalk altogether. Verify the old foreground's
        // projected offset and give it at most one unobserved frame: depth
        // below is always written from the actual current sample.
        if (allSky && depth <= -65535.0) {
            uint old = temporal_previousState(previousPixel).x;
            float z = temporal_depth(old);
            if (z > -65535.0 && z < 0.0 && (old & 3u) == 1u) {
                float unusedDepth;
                vec4 fg = temporal_project(outputUV, z, false, unusedDepth);
                if (temporal_projectedValid(fg) && length((temporal_projectedUV(fg) - previousUV) * uval_mainImageSize) < 2.0) {
                    anchorDepth = z;
                    mixedSky = true;
                }
            }
        }
        if (!mixedSky) { anchor = center; anchorDepth = depth; }
    }
    vec2 signalMoment = vec2(0.0);
    uvec2 previousState;
    vec4 history;
    if (stationary || previousUV.x < 0.0) {
        previousState = temporal_previousState(outputPixel);
        history = temporal_previousColor(outputPixel);
        signalMoment = temporal_signal(history.rgb) * temporal_unpackRelativeMoment(previousState.y);
    } else {
        vec2 sampleUV = (vec2(anchor) + 0.5 - uval_taaJitter) * uval_renderImageSizeRcp;
        vec3 normal = vec3(0.0, 0.0, 1.0);
        if (anchorDepth > -65535.0 && (depth > -65535.0 || any(notEqual(anchor, center)))) {
            gbufferData1_unpack(texelFetch(usam_gbufferSolidData1, anchor, 0), material);
            normal = material.geomNormal;
        }
        float plane = dot(normal, coords_toViewCoord(sampleUV, anchorDepth, global_camProjInverse));
        previousUV = temporal_projectOnPlane(outputUV, normal, plane, anchorDepth, material.isHand, expectedDepth);
        float unusedDepth;
        vec2 dx = temporal_projectOnPlane(outputUV + vec2(uval_mainImageSizeRcp.x, 0.0), normal, plane, anchorDepth, material.isHand, unusedDepth);
        vec2 dy = temporal_projectOnPlane(outputUV + vec2(0.0, uval_mainImageSizeRcp.y), normal, plane, anchorDepth, material.isHand, unusedDepth);
        mat2 footprint = mat2((dx - previousUV) * uval_mainImageSize, (dy - previousUV) * uval_mainImageSize);
        history = temporal_motionHistory(previousUV, footprint, expectedDepth, material.temporalReactive, mixedSky,
            !mixedSky && !material.temporalReactive && !material.isHand && depth > -65535.0, previousPixel, previousState, signalMoment);
    }
    TemporalState oldState = temporal_unpackState(previousState.y);
    if ((previousState.x & TEMPORAL_CUTOUT_LAYER) != 0u) {
        oldState.response = 0.0;
        oldState.confidence = 0.0;
    }
    float oldDepth = temporal_depth(previousState.x);
    bool sameCenterDepth = temporal_sameSurface(expectedDepth, oldDepth);
    bool surfacePresent = sameCenterDepth || (mixedSky && oldDepth <= -65535.0 && (previousState.x & 5u) == 1u);
    bool valid = frameCounter > 1 && global_taaResetFactor.z > 0.0 && previousUV.x >= 0.0
        && history.a > 0.0 && !any(isnan(history)) && !any(isinf(history));

    vec3 minColor = vec3(FP16_MAX);
    vec3 maxColor = vec3(-FP16_MAX);
    float minLuma = 1.0;
    float maxLuma = 0.0;
    vec3 nearestColor = vec3(0.0);
    float nearestDistance = 1e10;
    bool finiteNeighborhood = true;
    vec4 leaf = vec4(0.0), backing = vec4(0.0);
    // Keep opaque terrain separate until we know which discontinuity this
    // footprint contains. At a wooded skyline, distant trunks and leaves
    // can be nearly coplanar while the sky behind both is at infinity.
    vec4 opaque = vec4(0.0);
    vec2 opaquePosition = vec2(0.0);
    float nearOpaque = -65536.0, farOpaque = 0.0;
    int opaqueSamples = 0;
    int foregroundSamples = 0;
    uint leafMask = 0u, solidMask = 0u;
    vec2 leafPosition = vec2(0.0), backingPosition = vec2(0.0);
    float farLeaf = 0.0, nearLeaf = -65536.0, nearBacking = -65536.0;
    bool layerEligible = !material.temporalReactive && !material.isHand;
    bool onlySky = depth <= -65535.0;
    bool homogeneousDepth = true;
    bool cutoutPresent = mixedSky || material.terrainCutout;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 tap = clamp(center + ivec2(x, y), ivec2(0), uval_renderImageSizeI - 1);
            TemporalSample observation = temporal_sample(tap, renderQuery, renderToOutput);
            if (observation.luminance < 0.0) {
                finiteNeighborhood = false;
                continue;
            }
            // A jittered cutout can expose either surface in an unmoving pixel.
            float tapDepth = texelFetch(usam_gbufferSolidViewZ, tap, 0).r;
            uint tapData = texelFetch(usam_gbufferSolidData2, tap, 0).r;
            bool isLeaf = tapDepth > -65535.0 && bitfieldExtract(tapData, GBUFFER_TERRAIN_CUTOUT_BIT, 1) != 0u;
            uint bit = 1u << ((y + 1) * 3 + x + 1);
            if (tapDepth > -65535.0) solidMask |= bit;
            if (isLeaf) leafMask |= bit;
            layerEligible = layerEligible && (tapDepth <= -65535.0 || (tapData & ((1u << 24u) | (1u << 27u))) == 0u);
            vec2 distanceToSample = vec2(tap) - renderQuery;
            float kernel = max(1.0 - abs(distanceToSample.x), 0.02) * max(1.0 - abs(distanceToSample.y), 0.02);
            if (isLeaf) {
                ++foregroundSamples;
                leafPosition += kernel * distanceToSample;
                leaf += vec4(observation.color, 1.0) * kernel;
                nearLeaf = max(nearLeaf, tapDepth);
                farLeaf = min(farLeaf, tapDepth);
            } else if (tapDepth > -65535.0) {
                ++opaqueSamples;
                opaquePosition += kernel * distanceToSample;
                opaque += vec4(observation.color, 1.0) * kernel;
                nearOpaque = max(nearOpaque, tapDepth);
                farOpaque = min(farOpaque, tapDepth);
            } else {
                backingPosition += kernel * distanceToSample;
                backing += vec4(observation.color, 1.0) * kernel;
                nearBacking = max(nearBacking, tapDepth);
            }
            bool sameDepth = temporal_sameSurface(tapDepth, depth);
            homogeneousDepth = homogeneousDepth && sameDepth;
            if (stationary && !sameDepth) cutoutPresent = cutoutPresent || isLeaf;
            onlySky = onlySky && tapDepth <= -65535.0;
            if (stationary && !surfacePresent && !material.temporalReactive) {
                surfacePresent = temporal_sameSurface(tapDepth, oldDepth);
            }
            float distanceSquared = dot(observation.position, observation.position);
            if (distanceSquared < nearestDistance) {
                nearestDistance = distanceSquared;
                nearestColor = observation.color;
            }
            minLuma = min(minLuma, observation.luminance);
            maxLuma = max(maxLuma, observation.luminance);
            vec3 color = colors_RGBToYCoCg(observation.color);
            minColor = min(minColor, color);
            maxColor = max(maxColor, color);
        }
    }

    // A distant leaf against a bank can lose neighborhood support for just
    // one jitter phase. A valid center ray from that phase still measures
    // the background visible through the opening of a stationary pixel.
    bool hasFoliage = layerEligible && finiteNeighborhood && foregroundSamples > 0;
    bool stationaryBacking = stationary && (previousState.x & 3u) == 1u &&
        !material.temporalReactive && !material.isHand && texelFetch(usam_overlays, center, 0).a == 0.0;
    uint observedRay = TEMPORAL_NO_RAY;
    if (hasFoliage || stationaryBacking) {
        vec3 point = texelFetch(usam_main, center, 0).rgb;
        if (!any(isnan(point)) && !any(isinf(point))) observedRay = temporal_packRadiance(point, hasFoliage);
    }

    // Integrate the binary terrain hit independently of radiance. A bright
    // receiver and sky can both be seen through the same leaf openings.
    if (layerEligible && finiteNeighborhood && texelFetch(usam_overlays, center, 0).a == 0.0) {
        // Select a sky silhouette even when a jitter phase sees just the
        // neighboring opaque surface. Retain the convention across a fully
        // covered phase only when its foreground depth still agrees.
        bool priorSky = (previousState.x & TEMPORAL_CUTOUT_LAYER) != 0u
            && (previousState.y & (1u << 12u)) != 0u;
        // A fixed ray may see different leaves or opaque branches at each
        // jitter phase. Keep the sky/geometry partition while that foreground
        // depth is still in the footprint, including an all-opaque phase.
        bool skyLayer = backing.a > 0.0 || (priorSky && ((stationary && surfacePresent)
            || (leaf.a > 0.0 && temporal_sameSurface(oldDepth, max(nearLeaf, nearOpaque)))));
        if (skyLayer) {
            leaf += opaque;
            leafPosition += opaquePosition;
            foregroundSamples += opaqueSamples;
            nearLeaf = max(nearLeaf, nearOpaque);
            farLeaf = min(farLeaf, farOpaque);
        } else {
            backing = opaque;
            backingPosition = opaquePosition;
            nearBacking = nearOpaque;
        }
        bool pair = leaf.a > 0.0 && backing.a > 0.0;
        bool singleRay = all(lessThanEqual(abs(uval_cameraDelta), vec3(1e-5)));
        bool ordered = nearBacking < farLeaf + 0.025 * farLeaf;
        // With the camera center fixed all depths on a ray share one motion.
        // A translating ray follows the layer ordered in front of its backing.
        bool observedPair = pair && (ordered || (singleRay
            && (!homogeneousDepth || !temporal_sharedCutoutPlane(center, depth))));
        // Unordered depths can still describe one silhouette when their projected
        // separation across the measured edge is subpixel.
        vec2 separation = leafPosition / max(leaf.a, 1e-6) - backingPosition / max(backing.a, 1e-6);
        float separation2 = dot(separation, separation);
        vec2 edgeNormal = separation * inversesqrt(max(separation2, 1e-6));
        if (pair && !observedPair && !homogeneousDepth && separation2 > 0.04) {
            float z;
            vec4 f = temporal_project(outputUV, nearLeaf, false, z);
            vec4 b = temporal_project(outputUV, nearBacking, false, z);
            vec2 relative = (temporal_projectedUV(f) - temporal_projectedUV(b)) * uval_mainImageSize;
            observedPair = temporal_projectedValid(f) && temporal_projectedValid(b)
                && abs(dot(relative, edgeNormal)) < 0.35 && length(relative) < 1.0;
        }
        uint seed = previousState.x;
        if (!stationary && leaf.a == 0.0 && previousUV.x >= 0.0) seed = temporal_previousState(clamp(ivec2(previousUV * uval_mainImageSize), ivec2(0), uval_mainImageSizeI - 1)).x;
        bool missed = leaf.a == 0.0 && (seed & TEMPORAL_CUTOUT_LAYER) != 0u
            && bitfieldExtract(seed, 10, 3) < (stationary ? 7u : 2u);
        if (missed && nearBacking >= 1.025 * temporal_depth(seed)) {
            // A stationary interleaved crown can show its known opaque backing
            // at nearly the leaf depth. Reject a new, nearer or differently lit receiver.
            missed = false;
            if (stationary && nearBacking <= 0.90 * temporal_depth(seed)) {
                vec4 desc = temporal_previousEdge(outputPixel);
                vec3 receiver = colors_RGBToYCoCg(max(history.rgb - desc.a * desc.rgb, 0.0));
                vec3 error = abs(receiver - clamp(receiver, minColor, maxColor));
                missed = all(lessThanEqual(error, 0.03 * (vec3(0.05) + abs(receiver))));
            }
        }
        // Outside the 3x3 footprint a longer stem can still identify the
        // foreground during an empty phase. Without contemporary support,
        // retire it on motion instead of painting the newly revealed receiver.
        if (missed && !stationary) missed = temporal_stalkPresent(center, temporal_depth(seed));
        // All foreground is also a coverage observation. Keep the backing
        // endpoint across that phase when the reprojected layer is available.
        bool onlyLeaf = leaf.a > 0.0 && backing.a == 0.0 && (seed & TEMPORAL_CUTOUT_LAYER) != 0u;
        if (observedPair || missed || onlyLeaf) {
            float fgDepth = missed ? temporal_depth(seed) : nearLeaf;
            float priorZ, unusedZ;
            vec4 fgClip = temporal_project(outputUV, fgDepth, false, priorZ);
            vec4 bgClip = onlyLeaf ? fgClip : temporal_project(outputUV, nearBacking, false, unusedZ);
            vec2 fgUV = temporal_projectedUV(fgClip);
            float parallax = length((fgUV - temporal_projectedUV(bgClip)) * uval_mainImageSize);
            bool track = frameCounter > 1 && global_taaResetFactor.z > 0.0 && temporal_projectedValid(fgClip)
                && temporal_projectedValid(bgClip) && (!missed || parallax < 1.0);
            vec2 q = stationary ? vec2(outputPixel) : fgUV * uval_mainImageSize - 0.5;
            float oldArea = 0.0, oldMass = 0.0, oldFrames = 0.0;
            vec2 oldMoment = vec2(0.0);
            float oldDiagonal = 0.0;
            vec3 oldForeground = vec3(0.0), oldBackground = vec3(0.0);
            if (track) {
                for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x) {
                    if (stationary && (x != 0 || y != 0)) continue;
                    ivec2 tap = ivec2(floor(q)) + ivec2(x, y);
                    if (any(lessThan(tap, ivec2(0))) || any(greaterThanEqual(tap, uval_mainImageSizeI))) continue;
                    vec2 offset = q - vec2(tap), extent = max(1.0 - abs(offset), 0.0);
                    float area = extent.x * extent.y;
                    if (area == 0.0) continue;
                    uvec2 st = temporal_previousState(tap);
                    if ((st.x & TEMPORAL_CUTOUT_LAYER) == 0u
                        || (((st.y & (1u << 12u)) != 0u) != skyLayer)) continue;
                    // A fixed ray or pure camera rotation follows every depth
                    // on the ray. Neighboring leaves can exchange depth order
                    // without uncovering the background on that ray.
                    float oldDepth = temporal_depth(st.x);
                    if (!singleRay && !temporal_sameSurface(priorZ, oldDepth)) continue;
                    vec4 desc = temporal_previousEdge(tap), mean = temporal_previousColor(tap);
                    TemporalState shape = temporal_unpackState(st.y);
                    vec2 cm = temporal_shapeMoment(st.x) * shape.normal;
                    // Four cell means are stored as mean, axial moments and a diagonal residual.
                    vec2 axis = 4.0 * cm;
                    vec4 levels = clamp(desc.a + vec4(-axis.x-axis.y, axis.x-axis.y,
                        -axis.x+axis.y, axis.x+axis.y) + 0.5 * shape.response * vec4(1,-1,-1,1), 0.0, 1.0);
                    // Quantized moments may describe a subcell outside [0,1]. Restore
                    // the stored pixel integral after clipping before moving any area.
                    float decoded = dot(levels, vec4(0.25));
                    float correction = desc.a - decoded;
                    vec4 available = correction > 0.0 ? 1.0 - levels : levels;
                    levels += available * (correction / max(dot(available, vec4(0.25)), 1e-6));
                    mat2 mx = temporal_halfOverlap(offset.x), my = temporal_halfOverlap(offset.y);
                    mat2 moved = mx * mat2(levels.xy, levels.zw) * transpose(my);
                    if (!stationary && (skyLayer || singleRay)) {
                        vec2 gx = levels.yw - levels.xz;
                        vec2 gy = levels.zw - levels.xy;
                        bool alongX = abs(gx.x + gx.y) >= abs(gy.x + gy.y);
                        vec2 grad = alongX ? gx : gy;
                        // Rows with opposite slopes represent a hole or two
                        // independent edges. Keep their measured cell means.
                        float alignment = min(abs(grad.x), abs(grad.y));
                        if (grad.x * grad.y > 0.0 && alignment > 0.08) {
                            mat2 directed;
                            if (alongX) {
                                directed = mat2(temporal_moveEdgeRow(levels.xy, 2.0 * offset.x),
                                    temporal_moveEdgeRow(levels.zw, 2.0 * offset.x)) * transpose(my);
                            } else {
                                directed = mx * transpose(mat2(temporal_moveEdgeRow(levels.xz, 2.0 * offset.y),
                                    temporal_moveEdgeRow(levels.yw, 2.0 * offset.y)));
                            }
                            float fraction = smoothstep(0.08, 0.5, alignment);
                            moved += fraction * (directed - moved);
                        }
                    }
                    vec4 cells = vec4(moved[0], moved[1]);
                    float c = dot(cells, vec4(0.25)) / max(area, 1e-6);
                    oldMoment += vec2(dot(cells,vec4(-1,1,-1,1)),dot(cells,vec4(-1,-1,1,1))) * 0.0625;
                    oldDiagonal += dot(cells,vec4(1,-1,-1,1)) * 0.25;
                    oldMass += area;
                    oldArea += area * c;
                    // Each endpoint carries radiance over the part of the
                    // intersected footprint occupied by its own surface.
                    oldForeground += (area * c) * (mean.rgb + (1.0 - desc.a) * desc.rgb);
                    oldBackground += (area * (1.0 - c)) * (mean.rgb - desc.a * desc.rgb);
                    oldFrames += area * mean.a;
                }
            }
            if (observedPair || oldMass > 0.5) {
                oldForeground /= max(oldArea, 1e-6);
                oldBackground /= max(oldMass - oldArea, 1e-6);
                float spatialCoverage = leaf.a / max(leaf.a + backing.a, 1e-6);
                // Estimate the output footprint relative to the two observed classes.
                // In an ambiguous pattern the bilinear estimate carries the area.
                vec2 frontCenter = leafPosition / max(leaf.a, 1e-6);
                vec2 backCenter = backingPosition / max(backing.a, 1e-6);
                float centerDistance = -0.5 * dot(frontCenter + backCenter, edgeNormal);
                float projectedWidth = dot(abs(edgeNormal), 1.0 / renderToOutput);
                float edgeCoverage = clamp(0.5 + centerDistance / max(projectedWidth, 1e-4), 0.0, 1.0);
                float edgeSupport = pair ? smoothstep(0.25, 0.9, separation2) : 0.0;
                spatialCoverage = mix(spatialCoverage, edgeCoverage, 0.65 * edgeSupport);
                if (!stationary && pair) {
                    float mixedSupport = smoothstep(1.0, 3.0, float(min(foregroundSamples, 9 - foregroundSamples)));
                    // The existing 3x3 material count supplies a phase-insensitive area estimate.
                    // Let it steady the narrow subpixel estimate where both layers have support.
                    float neighborhoodCoverage = float(foregroundSamples) / 9.0;
                    // A receding silhouette may still surround a sky ray. Nearby foliage
                    // cannot increase the area of a footprint already measured to be open.
                    if (skyLayer && depth <= -65535.0) neighborhoodCoverage = min(neighborhoodCoverage, spatialCoverage);
                    spatialCoverage = mix(spatialCoverage, neighborhoodCoverage, 0.50 * mixedSupport);
                }
                vec3 front = missed ? oldForeground : leaf.rgb / leaf.a;
                vec3 back = onlyLeaf ? oldBackground : backing.rgb / backing.a;
                float coverage = spatialCoverage;
                vec2 cm = vec2(0.0);
                float diagonal = 0.0;
                float age = 1.0;
                // A fixed camera can alternate between two partitions of the
                // same three surfaces. Re-express the *color* of a supported
                // history in the new endpoints before starting its coverage
                // estimate. The old material mask is not transferable.
                if (stationary && oldMass == 0.0 && valid && observedPair
                    && (previousState.x & 2u) == 0u) {
                    vec3 delta = front - back;
                    float separationSquared = dot(delta, delta);
                    if (separationSquared > 1e-6) {
                        float fraction = clamp(dot(history.rgb - back, delta) / separationSquared, 0.0, 1.0);
                        vec3 error = back + fraction * delta - history.rgb;
                        float relativeError = dot(error, error) / separationSquared;
                        float agreement = 1.0 - smoothstep(0.0025, 0.0225, relativeError);
                        coverage = mix(spatialCoverage, fraction, agreement);
                        age += agreement * min(history.a, 16.0);
                    }
                }
                if (oldMass > 0.0) {
                    TemporalSample point = temporal_sample(center, renderQuery, renderToOutput);
                    // Assign a direct observation to exactly the output pixel containing its ray.
                    float weight = float(all(greaterThanEqual(point.position, vec2(-0.5)))
                        && all(lessThan(point.position, vec2(0.5))));
                    float hit = float(depth > -65535.0 && (skyLayer || material.terrainCutout));
                    float prior = oldArea + (1.0 - oldMass) * spatialCoverage;
                    vec2 signs = mix(vec2(-1.0), vec2(1.0), greaterThanEqual(point.position, vec2(0.0)));
                    float polarity = signs.x * signs.y;
                    float predictedHit = clamp(prior + 4.0 * dot(oldMoment, signs) + oldDiagonal * polarity, 0.0, 1.0);
                    vec2 normal = oldMoment / max(length(oldMoment), 1e-5);
                    vec2 bgMotion = (fgUV - temporal_projectedUV(bgClip)) * uval_mainImageSize;
                    vec2 fraction = fract(q);
                    vec2 interpolation = fraction * (1.0 - fraction);
                    float blur = dot(normal * normal, interpolation);
                    float disagreement = abs(hit - predictedHit);
                    float silhouetteError = abs(dot(normal, bgMotion)) + 0.15 * length(bgMotion);
                    float replacement = (1.0 - oldMass) + min(1.0, silhouetteError) * (0.3 + disagreement * weight);
                    float uncertainty = clamp(replacement + blur * 0.25, 0.0, 1.0);
                    float historyWeight = min(oldFrames, 1.0 / (1.0/384.0 + 0.18 * uncertainty));
                    age = max(historyWeight + weight, 0.125);
                    // A direct hit is a point measurement, even after the
                    // previous footprint loses most of its valid area.
                    float gain = weight / (age + ((!stationary && observedPair && foregroundSamples >= 2 && foregroundSamples <= 7 && !(skyLayer && hit == 0.0)) ? 3.0 : 0.0));
                    float residual = hit - predictedHit;
                    coverage = clamp(prior + gain * residual, 0.0, 1.0);
                    cm = oldMoment + gain * 0.25 * signs * residual;
                    diagonal = clamp(oldDiagonal + gain * polarity * residual, -0.5, 0.5);
                    // Partially exposed area uses its current endpoint immediately.
                    // Endpoint histories have different support across a parallax boundary.
                    float fgSupport = oldMass * oldArea / max(prior, 1e-4);
                    float bgSupport = oldMass * (oldMass - oldArea) / max(1.0 - prior, 1e-4);
                    float fgAge = min(historyWeight * prior, 128.0);
                    float bgAge = min(historyWeight * (1.0 - prior), 128.0) / (1.0 + 3.0 * parallax);
                    // A nearby canopy can contain several depths in the same input
                    // footprint. Its neighboring sky cannot validate this pixel's
                    // backing. Use the observed sky ray on a single depth cluster.
                    if (weight > 0.0 && depth <= -65535.0 && nearBacking <= -65535.0
                        && foregroundSamples >= 2 && foregroundSamples <= 6) {
                        float texelWidth = (-2.0 * nearLeaf) / (gbufferProjection[1][1] * uval_renderImageSize.y);
                        float depthSpread = (nearLeaf - farLeaf) / max(texelWidth, 1e-4);
                        float support = (1.0 - smoothstep(2.0, 5.0, depthSpread))
                            * (1.0 - smoothstep(0.02, 0.15, uncertainty));
                        vec3 sky = backing.rgb / max(backing.a, 1e-5);
                        float signal = max(temporal_signal(sky), 1e-4);
                        float variation = temporal_signal(abs(sky - point.color)) / signal;
                        float drift = temporal_signal(abs(oldBackground - point.color)) / signal;
                        support *= (1.0 - smoothstep(0.008, 0.035, variation)) * smoothstep(0.006, 0.025, drift);
                        bgAge = mix(bgAge, min(bgAge, 1.0), support);
                    }
                    float fgWeight = clamp(fgSupport, 0.0, 1.0) * fgAge / max(fgAge + weight * hit, 1e-4);
                    float bgWeight = clamp(bgSupport, 0.0, 1.0) * bgAge / max(bgAge + weight * (1.0 - hit), 1e-4);
                    // A partially shifted history has already been low-pass filtered.
                    // Assimilate a nearby foreground ray according to its distance
                    // from this output pixel. Coverage still uses the footprint hit.
                    float fgObservation = weight * hit;
                    if (!stationary && hit > 0.0 && !missed) {
                        vec2 tent = max(vec2(1.0) - abs(point.position), vec2(0.0));
                        fgObservation = max(fgObservation, tent.x * tent.y);
                        float diffusion = max(interpolation.x, interpolation.y);
                        fgAge = min(fgAge, 1.0 / (1.0 / 128.0 + diffusion));
                        fgWeight = clamp(fgSupport, 0.0, 1.0) * fgAge / max(fgAge + fgObservation, 1e-4);
                    }
                    // Foreground reprojection does not transport the backing
                    // under parallax. With no direct ray its nominal age alone
                    // would give the displaced old endpoint full weight.
                    if (!onlyLeaf && parallax > 0.0) {
                        bgWeight *= 1.0 - smoothstep(0.25, 1.0, parallax);
                    }
                    vec3 fgSample = fgObservation > 0.0 ? point.color : front;
                    vec3 bgSample = weight * (1.0 - hit) > 0.0 ? point.color : back;
                    front = mix(fgSample, oldForeground, fgWeight);
                    back = mix(bgSample, oldBackground, bgWeight);
                }
                if (!stationary && observedPair && parallax > 0.75 && (foregroundSamples == 3 || foregroundSamples == 6)) {
                    vec2 interval = temporal_silhouetteInterval(skyLayer ? solidMask : leafMask,
                        foregroundSamples, vec2(center) - renderQuery, renderToOutput);
                    float bounded = clamp(coverage, interval.x, interval.y);
                    if (bounded != coverage) {
                        // Adding or removing a uniform portion of the remaining
                        // class scales its centered moments by the same factor.
                        float keep = bounded < coverage ? bounded / max(coverage, 1e-6)
                            : (1.0 - bounded) / max(1.0 - coverage, 1e-6);
                        cm *= keep;
                        diagonal *= keep;
                        coverage = bounded;
                    }
                }
                coverage = unpackHalf2x16(packHalf2x16(vec2(clamp(coverage, 0.0, 1.0), 0.0))).x;
                vec3 contrast = front - back;
                vec3 rgb = clamp(back + coverage * contrast, 0.0, FP16_MAX);
                float mag = length(cm);
                vec2 n = mag > 1e-6 ? cm / mag : vec2(1.0, 0.0);
                uint flags = (temporal_packDepth(fgDepth, true, false, false, min(mag, 0.125)) & ~7168u) | TEMPORAL_CUTOUT_LAYER;
                if (missed) flags |= (bitfieldExtract(seed, 10, 3) + 1u) << 10u;
                temporal_storeHistory(outputPixel, vec4(rgb, age), vec4(contrast, coverage), flags,
                    cm * temporal_signal(contrast) / max(temporal_signal(rgb), 1e-6), skyLayer ? 1.0 / 31.0 : 0.0, 2.0 * diagonal, n, observedRay);
                return;
            }
        }
    }

    // Under a fixed camera, foreground leaves and what shows through their
    // holes are samples of the same pixel integral, even several layers apart.
    bool cutoutCoverage = stationary && !material.temporalReactive && (previousState.x & 2u) == 0u
        && (cutoutPresent || (previousState.x & 1u) != 0u) && (!homogeneousDepth || !sameCenterDepth);
    bool previousReactive = (previousState.x & 2u) != 0u;
    // A first terrain sample after an all-sky frame can arrive long after the
    // world entered. The sky-only integral contains no observations of it.
    bool wasOnlySky = (previousState.x & 4u) != 0u;
    bool newlyVisibleTerrain = stationary && wasOnlySky && !onlySky;
    valid = valid && (surfacePresent || cutoutCoverage)
        && previousReactive == material.temporalReactive && !newlyVisibleTerrain;
    if (!stationary && leaf.a == 0.0 && (previousState.x & TEMPORAL_CUTOUT_LAYER) != 0u) valid = false;
    if (!valid) {
        history = vec4(0.0);
        signalMoment = vec2(0.0);
    }
    vec3 current = vec3(0.0);
    float currentWeight = 0.0;
    vec3 predicted = vec3(0.0);
    float predictedWeight = 0.0;
    ivec2 origin = ivec2(floor(renderQuery));
    float signalMass = 0.0, signalSum = 0.0;
    vec2 positionSum = vec2(0.0), positionSignal = vec2(0.0);
    vec3 positionSecond = vec3(0.0);
    vec3 minAlbedo = material.albedo;
    vec3 maxAlbedo = material.albedo;
    vec2 fraction = homogeneousDepth ? fract(renderQuery) : smoothstep(vec2(0.0), vec2(1.0), fract(renderQuery));
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            ivec2 pixel = origin + ivec2(x, y);
            vec2 axisWeight = mix(1.0 - fraction, fraction, bvec2(x != 0, y != 0));
            float weight = axisWeight.x * axisWeight.y;
            TemporalSample observation = temporal_sample(pixel, renderQuery, renderToOutput);
            if (observation.luminance < 0.0) continue;
            if (homogeneousDepth && !stationary) {
                ivec2 tap = clamp(pixel, ivec2(0), uval_renderImageSizeI - 1);
                vec3 albedo = unpackUnorm4x8(texelFetch(usam_gbufferSolidData2, tap, 0).r).rgb;
                minAlbedo = min(minAlbedo, albedo);
                maxAlbedo = max(maxAlbedo, albedo);
            }
            current += weight * observation.color;
            currentWeight += weight;
            float sampleDepth = texelFetch(usam_gbufferSolidViewZ, clamp(pixel, ivec2(0), uval_renderImageSizeI - 1), 0).r;
            if (!temporal_sameSurface(depth, sampleDepth)) continue;
            float value = temporal_signal(observation.color);
            vec2 position = observation.position;
            signalMass += weight;
            signalSum += weight * value;
            positionSum += weight * position;
            positionSignal += weight * position * value;
            positionSecond += weight * position.xxy * position.xyy;
            if (!valid || stationary) continue;
            vec2 sampleUV = outputUV + observation.position * uval_mainImageSizeRcp;
            float sampleExpectedDepth;
            vec4 priorClip = temporal_project(sampleUV, sampleDepth, material.isHand, sampleExpectedDepth);
            if (!temporal_projectedValid(priorClip)) continue;
            vec2 priorUV = temporal_projectedUV(priorClip);
            ivec2 priorPixel = ivec2(priorUV * uval_mainImageSize);
            uvec2 sampleState = temporal_previousState(priorPixel);
            if (((sampleState.x & 2u) != 0u) != material.temporalReactive
                || !temporal_sameSurface(sampleExpectedDepth, temporal_depth(sampleState.x))) continue;
            vec3 pointPrediction = temporal_predictPoint(priorUV, priorPixel, sampleState);
            if (any(isnan(pointPrediction)) || any(isinf(pointPrediction))) continue;
            predicted += weight * pointPrediction;
            predictedWeight += weight;
        }
    }

    current = currentWeight > 0.0 ? current / currentWeight : nearestColor;
    uint translucentMaterial = texelFetch(usam_gbufferTranslucentData1, center, 0).a >> 16;
    #ifdef SETTING_SCREENSHOT_MODE
    #ifdef SETTING_VIDEO_RENDER_MODE
    float maxFrames = 32.0;
    #else
    float maxFrames = 1024.0;
    #endif
    #else
    float maxFrames = mix(4.0, 128.0, global_motionFactor.w);
    if (translucentMaterial == MATERIAL_ID_WATER) maxFrames = min(maxFrames, 8.0);
    #endif
    float overlay = texelFetch(usam_overlays, center, 0).a;
    if (material.temporalReactive) maxFrames = min(maxFrames, 2.0);
    maxFrames = mix(maxFrames, 2.0, clamp(overlay, 0.0, 1.0));
    float frames = valid ? min(history.a + 1.0, maxFrames) : 1.0;
    vec3 range = maxColor - minColor;
    vec3 previous = colors_YCoCgToRGB(clamp(colors_RGBToYCoCg(history.rgb), minColor, maxColor));
    vec3 boundedResidual = clamp(colors_RGBToYCoCg(current - predicted), -0.25 * range, 0.25 * range);
    vec3 corrected = previous + colors_YCoCgToRGB(boundedResidual);
    float predict = smoothstep(0.75, 0.999, predictedWeight) * smoothstep(3.0, 10.0, frames);
    vec3 outputColor = mix(previous, mix(current, corrected, predict), 1.0 / frames);

    float residualLuma = colors_RGBToYCoCg(current - predicted).x;
    float response = predictedWeight > 0.99 ? residualLuma / (1.0 + abs(residualLuma) + max(0.0, maxColor.x)) : 0.0;
    bool persistentChange = valid && response * oldState.response > 0.045 * 0.045
        && min(abs(response), abs(oldState.response)) > 0.045;
    if (persistentChange) {
        frames = min(frames, 3.0);
        outputColor = mix(previous, current, 1.0 / frames);
    }
    vec4 edge = vec4(0.0);
    vec2 moment = vec2(0.0);
    vec2 normal = vec2(1.0, 0.0);
    float confidence = 0.0;
    vec2 oldShape = oldState.normal * temporal_shapeMoment(previousState.x);
    vec4 oldEdge = valid && (previousState.x & TEMPORAL_CUTOUT_LAYER) == 0u ? temporal_previousEdge(previousPixel) : vec4(0.0);
    vec2 previousOffset = previousUV * uval_mainImageSize - vec2(previousPixel) - 0.5;
    bool fullNeighborhood = finiteNeighborhood && all(greaterThan(center, ivec2(0))) && all(lessThan(center, uval_renderImageSizeI - 1));
    bool fitContour = stationary || !homogeneousDepth || length(maxAlbedo - minAlbedo) > 0.015;
    if (fitContour && maxLuma - minLuma >= 0.07 && overlay == 0.0 && fullNeighborhood && !material.temporalReactive) {
        vec3 foreground = vec3(0.0);
        vec3 background = vec3(0.0);
        vec2 foregroundCenter = vec2(0.0);
        vec2 backgroundCenter = vec2(0.0);
        vec3 foregroundSecondMoment = vec3(0.0);
        float foregroundCount = 0.0;
        float backgroundCount = 0.0;
        float foregroundMin = maxLuma;
        float backgroundMax = minLuma;
        float cut = 0.5 * (minLuma + maxLuma);
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                TemporalSample observation = temporal_sample(center + ivec2(x, y), renderQuery, renderToOutput);
                if (observation.luminance >= cut) {
                    foreground += observation.color;
                    foregroundCenter += observation.position;
                    foregroundSecondMoment += observation.position.xxy * observation.position.xyy;
                    foregroundCount += 1.0;
                    foregroundMin = min(foregroundMin, observation.luminance);
                } else {
                    background += observation.color;
                    backgroundCenter += observation.position;
                    backgroundCount += 1.0;
                    backgroundMax = max(backgroundMax, observation.luminance);
                }
            }
        }
        if (foregroundCount >= 2.0 && backgroundCount >= 3.0 && foregroundMin - backgroundMax >= 0.76 * (maxLuma - minLuma)) {
            TemporalFootprint footprint = TemporalFootprint(0.0, vec2(0.0));
            bool aligned = false;
            bool strip = false;
            vec2 direction = foregroundCenter / foregroundCount - backgroundCenter / backgroundCount;
            float lengthSquared = dot(direction, direction);
            if (foregroundCount >= 3.0 && lengthSquared > 0.0001) {
                TemporalContour contour = temporal_makeContour(direction * inversesqrt(lengthSquared));
                for (int y = -1; y <= 1; ++y) {
                    for (int x = -1; x <= 1; ++x) {
                        TemporalSample observation = temporal_sample(center + ivec2(x, y), renderQuery, renderToOutput);
                        temporal_observe(contour, observation.position, observation.luminance >= cut);
                    }
                }
                if (temporal_contourValid(contour)) {
                    normal = contour.normal;
                    aligned = valid && oldEdge.a > 0.0 && dot(oldShape, contour.normal) > 0.015;
                    if (aligned) {
                        vec2 previousNormal = normalize(oldShape);
                        float priorBoundary = temporal_boundaryForCoverage(previousNormal, oldEdge.a) - dot(previousNormal, previousOffset);
                        float uncertainty = mix(0.45, 0.08, oldState.confidence);
                        float lower = max(contour.backgroundBoundary, priorBoundary - uncertainty);
                        float upper = min(contour.foregroundBoundary, priorBoundary + uncertainty);
                        aligned = upper > lower;
                        if (aligned) {
                            contour.backgroundBoundary = lower;
                            contour.foregroundBoundary = upper;
                        }
                    }
                    footprint = temporal_contourFootprint(contour);
                }
            }
            if (footprint.coverage == 0.0 && foregroundCount <= 4.0) {
                footprint = temporal_fitStrip(center, renderQuery, renderToOutput, cut,
                    foregroundCenter / foregroundCount, foregroundSecondMoment / foregroundCount, normal);
                strip = footprint.coverage > 0.0;
                aligned = strip && valid && oldEdge.a < 0.0 && abs(dot(oldState.normal, normal)) > 0.92
                    && abs(-oldEdge.a - footprint.coverage) < 0.18;
            }
            if (footprint.coverage > 0.0 && footprint.coverage < 1.0) {
                vec3 observedContrast = foreground / foregroundCount - background / backgroundCount;
                vec3 contrast = observedContrast;
                confidence = 0.25;
                if (aligned) {
                    vec3 stableDelta = abs(oldEdge.rgb - observedContrast);
                    float colorChange = max(max(stableDelta.r, stableDelta.g), stableDelta.b);
                    float reference = max(length(observedContrast), 0.01);
                    if (colorChange < reference * 0.15) {
                        contrast = mix(oldEdge.rgb, observedContrast, 1.0 / min(frames, 8.0));
                        confidence = min(oldState.confidence + 0.25, 1.0);
                    }
                }
                float coverage = unpackHalf2x16(packHalf2x16(vec2(footprint.coverage, 0.0))).x;
                contrast = vec3(unpackHalf2x16(packHalf2x16(contrast.rg)),
                    unpackHalf2x16(packHalf2x16(vec2(contrast.b, 0.0))).x);
                // The sign identifies a strip, which needs two boundaries for point prediction.
                edge = vec4(contrast, strip ? -coverage : coverage);
                moment = footprint.firstMoment;
                vec3 fittedColor = background / backgroundCount + coverage * contrast;
                float fitWeight = homogeneousDepth ? confidence / frames : confidence;
                outputColor = mix(outputColor, fittedColor, fitWeight);
            }
        }
    }

    if (!onlySky && edge.a == 0.0 && oldEdge.a < 0.0 && oldState.confidence > 0.65
        && maxLuma - minLuma < 0.035 && fullNeighborhood && overlay == 0.0 && !material.temporalReactive) {
        vec3 background = max(temporal_previousColor(previousPixel).rgb + oldEdge.a * oldEdge.rgb, 0.0);
        if (length(current - background) < 0.1 * max(length(oldEdge.rgb), 0.01)) {
            TemporalFootprint carried = temporal_missedStrip(center, renderQuery, renderToOutput, oldState, -oldEdge.a, temporal_shapeMoment(previousState.x), previousOffset);
            if (carried.coverage > 0.0) {
                float coverage = unpackHalf2x16(packHalf2x16(vec2(carried.coverage, 0.0))).x;
                edge = vec4(oldEdge.rgb, -coverage);
                moment = carried.firstMoment;
                normal = oldState.normal;
                confidence = oldState.confidence * 0.78;
                outputColor = current + coverage * edge.rgb;
            }
        }
    }

    if (mixedSky && valid && overlay == 0.0 && translucentMaterial != MATERIAL_ID_WATER) {
        TemporalSample point = temporal_sample(center, renderQuery, renderToOutput);
        vec2 axisWeight = 1.0 - smoothstep(vec2(0.35), vec2(0.8), abs(point.position));
        float weight = point.luminance >= 0.0 ? axisWeight.x * axisWeight.y : 0.0;
        frames = min(history.a + weight, 10.0);
        outputColor = mix(onlySky ? mix(previous, history.rgb, 0.5) : previous, point.color, weight / max(frames, 1.0));
        frames = max(frames, 0.125);
    }

    if (stationary && !material.temporalReactive && overlay == 0.0 && translucentMaterial != MATERIAL_ID_WATER) {
        // Integrate the actual point samples inside this output pixel. At reduced
        // resolution some phases have no observation in its footprint.
        TemporalSample point = temporal_sample(center, renderQuery, renderToOutput);
        bool hit = all(lessThanEqual(abs(point.position), vec2(0.5))) && point.luminance >= 0.0;
        vec2 spatial = 1.0 - smoothstep(vec2(0.35), vec2(0.70), abs(point.position));
        float weight = point.luminance >= 0.0 ? spatial.x * spatial.y : 0.0;
        frames = min(history.a + weight, 192.0);
        vec3 priorColor = onlySky && history.a < 4.0 ? previous : history.rgb;
        outputColor = valid ? mix(priorColor, point.color, weight / max(frames, 1.0)) : (hit ? point.color : current);
        // A spatial bootstrap is retired on the first observed phase.
        frames = max(frames, 0.125);
        // Two consecutive neighborhoods entirely to one side of the stored
        // luminance indicate a changed surface color, even at zero velocity.
        float priorLuma = colors_RGBToYCoCg(history.rgb).x;
        float outside = clamp(priorLuma, minColor.x, maxColor.x) - priorLuma;
        response = valid ? outside / (0.15 + max(priorLuma, maxColor.x)) : 0.0;
        bool changed = min(abs(response), abs(oldState.response)) > 0.06 && response * oldState.response > 0.0;
        if (changed && !cutoutCoverage) {
            outputColor = current;
            frames = 1.0;
            oldEdge = vec4(0.0);
        }

        // The contour estimates describe the two display colors. Keep their
        // temporal expectation separate from the scene-linear pixel integral.
        float shapeWeight = 1.0 / min(max(frames, 1.0), 16.0);
        if (valid && oldEdge.a != 0.0 && (edge.a == 0.0 || edge.a * oldEdge.a > 0.0)) {
            if (edge.a == 0.0) {
                edge = oldEdge;
                normal = oldState.normal;
                confidence = max(oldState.confidence - 0.0625, 0.0);
                moment = oldShape;
                if (confidence == 0.0) edge = vec4(0.0);
            } else {
                edge = mix(oldEdge, edge, shapeWeight);
                moment = mix(oldShape, moment, shapeWeight);
                confidence = mix(oldState.confidence, confidence, max(shapeWeight, 0.0625));
            }
        }
    }

    if (nearestDistance == 1e10 || any(isnan(outputColor)) || any(isinf(outputColor))
        || any(isnan(edge)) || any(isinf(edge))) {
        outputColor = nearestColor;
        frames = 0.0;
        edge = vec4(0.0);
        moment = vec2(0.0);
        confidence = 0.0;
        response = 0.0;
        signalMoment = vec2(0.0);
        signalMass = 0.0;
    }
    outputColor = clamp(outputColor, 0.0, FP16_MAX);
    if (stationary && frames > 1.0) {
        // Sub-ULP updates must contribute to a running mean in RGBA16F.
        float roundingPhase = fract(float((frameCounter * 13) & 63) * (1.0 / 64.0)
            + dot(vec2(outputPixel & 63), vec2(0.147, 0.361)));
        outputColor = dither_fp16(outputColor, roundingPhase);
    }
    bool skyOnlyHistory = onlySky && (!stationary || !valid || wasOnlySky);
    float meanSignal = temporal_signal(outputColor);
    vec2 fittedSignalBound = vec2(0.0);
    if (signalMass > 0.0) {
        vec2 centerPosition = positionSum / signalMass;
        vec3 covariance = positionSecond / signalMass - centerPosition.xxy * centerPosition.xyy;
        vec2 colorCovariance = (positionSignal - centerPosition * signalSum) / signalMass;
        vec2 observed = temporal_fitSlope(covariance, colorCovariance, 12.0 * signalMoment) / 12.0;
        // A uniform output pixel has covariance I/12. If the observations
        // cover less in any direction, their extrema cannot bound the full ramp.
        vec2 excess = covariance.xz - vec2(1.0 / 12.0);
        bool partialSupport = min(excess.x, excess.y) < 0.0 || excess.x * excess.y < covariance.y * covariance.y;
        if (partialSupport) fittedSignalBound = abs(observed);
        signalMoment = mix(signalMoment, observed, min(1.0, signalMass / max(frames, 1.0)));
        TemporalSample point = temporal_sample(center, renderQuery, renderToOutput);
        if (valid && all(lessThanEqual(abs(point.position), vec2(0.5)))) {
            // Combine the transported continuous pixel with this point, centering
            // both position and signal before solving the rank-one update.
            vec2 position = point.position;
            float blend = 1.0 / max(frames, 1.0);
            float error = temporal_signal(point.color - history.rgb) - dot(12.0 * signalMoment, position);
            signalMoment += blend * position * error / (1.0 + 12.0 * blend * dot(position, position));
        }
    }
    // The largest first moment attainable between two observed extrema is
    // a step covering the corresponding fraction of the unit-width pixel.
    float lower = max(meanSignal - minColor.x, 0.0);
    float upper = max(maxColor.x - meanSignal, 0.0);
    float bound = 0.5 * lower * upper / max(lower + upper, 1e-8);
    vec2 signalBound = max(vec2(bound), fittedSignalBound);
    signalMoment = clamp(signalMoment, -signalBound, signalBound);
    vec2 relativeMoment = meanSignal > 1e-6 ? signalMoment / meanSignal : vec2(0.0);
    uint historyDepth = temporal_packDepth(depth, cutoutPresent, material.temporalReactive, skyOnlyHistory, dot(moment, normal));
    temporal_storeHistory(outputPixel, vec4(outputColor, frames), edge, historyDepth, relativeMoment, confidence, response, normal, observedRay);
}

#else

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (all(lessThan(pixel, uval_mainImageSizeI))) {
        vec3 exposed = texelFetch(usam_main, pixel, 0).rgb * exp2(global_aeData.cameraEV);
        imageStore(uimg_main, pixel, vec4(clamp(exposed, 0.0, FP16_MAX), 1.0));
    }
}

#endif
