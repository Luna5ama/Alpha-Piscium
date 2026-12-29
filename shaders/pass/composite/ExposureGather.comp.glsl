#define GLOBAL_DATA_MODIFIER buffer
#include "/util/Math.glsl"

layout(local_size_x = 256) in;
const ivec3 workGroups = ivec3(1, 1, 1);
shared uint cumulative[256];
shared vec2 partial[256];
#ifdef SETTING_DEBUG_AE
shared uint largest;
#endif

// One workgroup covers the histogram. Every lane takes part in all reductions.
vec2 meterSum(vec2 value) {
    uint i = gl_LocalInvocationIndex;
    partial[i] = value;
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (i < stride) partial[i] += partial[i + stride];
        barrier();
    }
    vec2 result = partial[0];
    barrier();
    return result;
}

// Interpolate the existing dark/bright scene targets in stops.
float meterEV(float logY) {
    const vec2 levels = vec2(SETTING_EXPOSURE_AVG_LUM_MIN_TARGET, SETTING_EXPOSURE_AVG_LUM_MAX_TARGET) / 255.0;
    float key = pow(smoothstep(-13.0, -2.0, logY), exp2(SETTING_EXPOSURE_AVG_LUM_TARGET_CURVE));
    return mix(log2(levels.x), log2(levels.y), key) - logY;
}

void main() {
    uint i = gl_LocalInvocationIndex;
    uint votes = global_aeData.histogram[i];
    global_aeData.histogram[i] = 0u;
    cumulative[i] = votes;
    #ifdef SETTING_DEBUG_AE
    global_aeData.debugHistogram[i] = votes;
    if (i == 0u) largest = 0u;
    #endif
    barrier();
    #ifdef SETTING_DEBUG_AE
    atomicMax(largest, votes);
    #endif

    for (uint stride = 1u; stride < 256u; stride <<= 1u) {
        uint addend = i >= stride ? cumulative[i - stride] : 0u;
        barrier();
        cumulative[i] += addend;
        barrier();
    }

    // Split boundary bins by weight. The second interval spans the 25th to 50th percentiles.
    const float low = SETTING_EXPOSURE_S_PERCENT * 0.01;
    const float high = SETTING_EXPOSURE_H_PERCENT * 0.01;
    const vec2 begin = vec2(low, 0.25);
    const vec2 end = vec2(1.0 - high, 0.5);
    float total = max(float(cumulative[255]), 1.0);
    float before = float(cumulative[i] - votes) / total;
    float after = float(cumulative[i]) / total;
    vec2 weight = max(min(end, after) - max(begin, before), vec2(0.0)) / (end - begin);
    float bin = -24.0 + (float(i) + 0.5) * (40.0 / 256.0);
    vec2 means = meterSum(weight * bin);

    // Include the trimmed highlights in a separate area estimate. Each bin has
    // bounded influence regardless of emission strength, with half weight at Y = 4.
    float logY = means.x;
    float referenceEV = meterEV(logY);
    float bright = 1.0 / (1.0 + exp2(min(4.0 * (2.0 - bin - referenceEV), 64.0)));
    float coverage = meterSum(vec2(bright * float(votes) / total, 0.0)).x;

    if (i == 0u) {
        #ifdef SETTING_DEBUG_AE
        global_aeData.maxBinWeight = largest;
        #endif
        if (cumulative[255] > 0u) {
            global_aeData.meteredLogY = logY;
            // Let the lower midtones sit one stop below their own key. Limit the
            // lift to 1/4 EV and the pull-down to 1 1/4 EV as bright area grows.
            float reserve = 1.25 * coverage / (coverage + 0.5 * high);
            float target = clamp(meterEV(means.y) - 1.0, referenceEV - reserve, referenceEV + 0.25);
            target = clamp(target, min(SETTING_EXPOSURE_MIN_EV, SETTING_EXPOSURE_MAX_EV), max(SETTING_EXPOSURE_MIN_EV, SETTING_EXPOSURE_MAX_EV));
            global_aeData.targetEV = target;
            #ifndef SETTING_EXPOSURE_MANUAL
            float blend = 1.0 - exp2(-frameTime * 60.0 / exp2(SETTING_EXPOSURE_AVG_LUM_TIME));
            global_aeData.cameraEV = mix(global_aeData.cameraEV, target, blend);
            #endif
        }
        gbufferPrevModelViewInverse = gbufferModelViewInverse;
        global_prevCameraDelta = uval_cameraDelta;
        global_shadowView = shadowModelView;
        global_shadowViewInverse = shadowModelViewInverse;
    }
}