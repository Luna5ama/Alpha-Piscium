#define GLOBAL_DATA_MODIFIER buffer
#define HAND_INCIDENT_PARTIALS
#include "/util/Math.glsl"

layout(local_size_x = 64) in;
const ivec3 workGroups = ivec3(1, 1, 1);

shared float guideWeight[64];
void main() {
    uint coefficient = gl_LocalInvocationIndex;
    float observed = 0.0;
    for (int group = 0; group < handGuidePartial.length(); ++group) {
        observed += handGuidePartial[group][coefficient];
    }
    observed *= 64.0 / float(SETTING_HAND_SH_RAYS);
    bool reset = distance(cameraPosition, previousCameraPosition) >= 16.0;
    float weight = mix(observed, handGuide[coefficient].x, reset ? 0.0 : 0.9375);
    guideWeight[coefficient] = weight;
    barrier();
    if (coefficient == 0u) {
        float total = 0.0;
        for (int i = 0; i < 64; ++i) total += guideWeight[i];
        float prefix = 0.0;
        for (int i = 0; i < 64; ++i) {
            prefix += guideWeight[i];
            float uniformCDF = float(i + 1) / 64.0;
            // Reserve a quarter of the rays for discovering changing or previously dark directions.
            float cdf = total > 0.0 ? mix(prefix / total, uniformCDF, 0.25) : uniformCDF;
            handGuide[i] = vec2(guideWeight[i], cdf);
        }
    }
    if (coefficient >= 9u) return;
    vec3 sum = vec3(0.0);
    for (int group = 0; group < handIncidentPartial.length(); ++group) {
        sum += handIncidentPartial[group][coefficient].rgb;
    }
    vec3 fresh = sum * (4.0 * PI / float(SETTING_HAND_SH_RAYS));
    vec4 old = handIncidentSH[coefficient];
    float history = old.w * float(distance(cameraPosition, previousCameraPosition) < 16.0) * (0.01 * SETTING_HAND_SH_HISTORY);
    handIncidentSH[coefficient] = vec4(mix(fresh, old.rgb, history), 1.0);
}
