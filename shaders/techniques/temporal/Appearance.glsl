#ifndef INCLUDE_techniques_temporal_Appearance_glsl
#define INCLUDE_techniques_temporal_Appearance_glsl a

#include "/techniques/temporal/CoveredRadiance.glsl"
#include "/util/GBufferData.glsl"

vec3 post_applyPurkinje(vec3 hdrColor);

// The two material endpoints have already passed through the display transform.
// Reproject their visible mixture before overlays and output dithering. The
// scene-linear color/coverage history used by lighting and exposure stays independent.
vec4 temporal_cubicWeights(float t, float tangent) {
    float t2 = t * t, t3 = t2 * t;
    float h10 = tangent * (t - 2.0 * t2 + t3);
    float h11 = tangent * (t3 - t2);
    return vec4(-h10, 1.0 - 3.0*t2 + 2.0*t3 - h11,
        3.0*t2 - 2.0*t3 + h10, h11);
}

float temporal_translationParallax(vec2 uv, float depth) {
    vec3 translation = mat3(gbufferPrevModelView) * uval_cameraDelta;
    if (depth <= -65535.0 || dot(translation, translation) < 1e-10) return 0.0;
    vec3 ray = coords_toViewCoord(uv, depth, global_camProjInverse);
    ray = mat3(gbufferPrevModelView) * (mat3(gbufferModelViewInverse) * ray);
    vec4 distant = global_prevCamProj * vec4(ray, 0.0);
    vec4 front = global_prevCamProj * vec4(ray + translation, 1.0);
    if (min(distant.w, front.w) <= 0.0) return 0.0;
    vec2 relative = (front.xy / front.w - distant.xy / distant.w) * (0.5 * uval_mainImageSize);
    return length(relative);
}

// Correct the visible area once. A jittered spatial sample is a weak area
// observation, so carrying this bound into the next geometric history would
// repeatedly fill genuine holes on an isolated, well-tracked leaf.
float temporal_visibleSkyCoverage(ivec2 pixel, uvec2 surface, float coverage) {
    if ((surface.x & TEMPORAL_CUTOUT_LAYER) == 0u || (surface.y & (1u << 12u)) == 0u) return coverage;
    vec2 uv = (vec2(pixel) + 0.5) * uval_mainImageSizeRcp;
    float support = clamp(temporal_translationParallax(uv, temporal_depth(surface.x)) - 1.0, 0.0, 1.0);
    if (support <= 0.0) return coverage;

    vec2 center = uv * uval_renderImageSize + uval_taaJitter;
    ivec2 base = ivec2(floor(center - 0.5));
    if (any(lessThan(base, ivec2(0))) || any(greaterThanEqual(base + 1, uval_renderImageSizeI))) return coverage;
    vec2 phase = fract(center - 0.5);
    vec4 z = textureGather(usam_gbufferSolidViewZ, center / vec2(textureSize(usam_gbufferSolidViewZ, 0)), 0);
    vec4 hit = step(vec4(-65535.0), z);
    float current = mix(mix(hit.w, hit.z, phase.x), mix(hit.x, hit.y, phase.x), phase.y);
    // Near the center of an input texel, a single binary ray accounts
    // for almost the entire bilinear estimate. Its hit or miss cannot
    // constrain the visible area as tightly as four independent rays.
    vec2 squared = phase * phase + (1.0 - phase) * (1.0 - phase);
    float variance = 2.706 * squared.x * squared.y;
    float radius = sqrt(variance * (current * (1.0 - current) + 0.25 * variance));
    vec2 interval = (current + 0.5 * variance + vec2(-radius, radius)) / (1.0 + variance);
    // Keep the disocclusion bound on the leaf contribution when the foreground leaves the ray.
    interval.y = min(interval.y, current + 0.35);
    return mix(coverage, clamp(coverage, interval.x, interval.y), support);
}

// The half-float alpha is a normal, finite carrier for a quarter-stop EV
// and a six-bit count of rays actually integrated at this pixel. The sign
// marks a moving sample. Zero is reserved for invalid history.
float temporal_appearanceTag(float ev, uint samples, bool moving) {
    uint exposure = uint(clamp(round(ev * 4.0), -224.0, 223.0) + 224.0);
    uint payload = 1024u + 64u * exposure + min(samples, 63u);
    float value = unpackHalf2x16(payload).x;
    return moving ? -value : value;
}

uint temporal_appearancePayload(float tag) {
    return (packHalf2x16(vec2(abs(tag), 0.0)) & 65535u) - 1024u;
}

float temporal_appearanceEV(uint payload) {
    return (float(payload >> 6u) - 224.0) * 0.25;
}

// All material samples share the same rotation. Under translation the
// nearest depth bounds how far any sample in the footprint can move
// relative to sky. Keep the visible mixture when those motions coincide.
float temporal_commonMotion(ivec2 pixel) {
    if (dot(uval_cameraDelta, uval_cameraDelta) < 1e-10) return 1.0;
    vec2 uv = (vec2(pixel) + 0.5) * uval_mainImageSizeRcp;
    ivec2 center = ivec2(uv * uval_renderImageSize + uval_taaJitter);
    float depth = -65536.0;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        ivec2 p = clamp(center + ivec2(x,y), ivec2(0), uval_renderImageSizeI - 1);
        depth = max(depth, texelFetch(usam_gbufferSolidViewZ, p, 0).r);
    }
    return 1.0 - smoothstep(0.85, 1.6, temporal_translationParallax(uv, depth));
}

vec3 temporal_transportAppearance(ivec2 pixel, float depth, vec3 current, uint observedRay, vec3 bloom, uint radiance, float coverage, float commonMotion, out uint samples, out bool moving) {
    samples = 0u;
    moving = false;
    if (frameCounter <= 1 || global_taaResetFactor.z <= 0.0) return current;
    vec2 uv = (vec2(pixel) + 0.5) * uval_mainImageSizeRcp;
    vec3 ray = coords_toViewCoord(uv, -1.0, global_camProjInverse);
    vec3 oldRay = mat3(gbufferPrevModelView) * (mat3(gbufferModelViewInverse) * ray);
    vec4 previous = vec4(oldRay, 0.0);
    float motionDepth = depth;
    if ((radiance >> 31u) != 0u && (coverage <= 0.0 || coverage >= 0.95) &&
        dot(uval_cameraDelta, uval_cameraDelta) > 1e-10) {
        // A fully covered canopy can span several leaf planes in a single
        // input footprint. Follow the visible front plane under translation.
        ivec2 center = ivec2(uv * uval_renderImageSize);
        for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
            ivec2 p = clamp(center + ivec2(x, y), ivec2(0), uval_renderImageSizeI - 1);
            uint material = texelFetch(usam_gbufferSolidData2, p, 0).r;
            if (bitfieldExtract(material, GBUFFER_TERRAIN_CUTOUT_BIT, 1) != 0u) {
                motionDepth = max(motionDepth, texelFetch(usam_gbufferSolidViewZ, p, 0).r);
            }
        }
    }
    if (motionDepth > -65535.0) previous = coord_viewCurrToPrev(vec4(ray * -motionDepth, 1.0), false);
    vec4 clip = global_prevCamProj * previous;
    if (clip.w <= 0.0 || any(greaterThanEqual(abs(clip.xy), clip.ww))) return current;
    vec2 q = (clip.xy / clip.w * 0.5 + 0.5) * uval_mainImageSize - 0.5;
    vec2 motion = q - vec2(pixel);
    moving = max(abs(motion.x), abs(motion.y)) > 0.04;
    ivec2 base = ivec2(floor(q));
    if (any(lessThan(base, ivec2(1))) || any(greaterThanEqual(base + 2, uval_mainImageSizeI))) return current;

    ivec2 nearest = ivec2(floor(q + 0.5));
    vec4 prior = history_temporalAppearance_fetch(nearest);
    uint priorTag = temporal_appearancePayload(prior.a);
    if (prior.a == 0.0 || abs(temporal_appearanceEV(priorTag) - global_aeData.cameraEV) > 0.25) return current;
    vec2 sampleGrid = uv * uval_renderImageSize + uval_taaJitter;
    vec2 offset = (floor(sampleGrid) + 0.5 - sampleGrid) * uval_mainImageSize / uval_renderImageSize;
    if (!moving) {
        if (prior.a < 0.0) {
            // On the first stationary frame the previous frame already
            // ended at this camera pose. Keep its appearance if the same
            // foreground surface still occupies the reprojected pixel.
            uint previousSurface = temporal_previousState(nearest).x;
            if ((previousSurface & 3u) != 1u ||
                abs(temporal_depth(previousSurface) - depth) > max(0.04, -depth * 0.04)) return current;
        }
        uint priorSamples = prior.a < 0.0 ? 0u : priorTag & 63u;
        bool integrate = (observedRay >> 31u) != 0u || (priorSamples > 0u && observedRay != TEMPORAL_NO_RAY);
        if (integrate && all(lessThan(abs(uval_cameraDelta), vec3(1e-5)))) {
            // Average the display-light contribution of the individual ray.
            // This integral survives a phase changing the local partition from
            // sky/geometry to leaf/terrain. A phase without a ray in this
            // pixel carries its last estimate without adding a spatial sample.
            samples = priorSamples;
            vec3 initial = prior.a < 0.0 ? current : prior.rgb;
            if (any(lessThan(offset, vec2(-0.5))) || any(greaterThanEqual(offset, vec2(0.5)))) return initial;
            vec3 sampleScene = temporal_unpackRadiance(observedRay) * exp2(global_aeData.cameraEV) + bloom;
            vec4 sampleColor = vec4(post_applyPurkinje(sampleScene), 1.0);
            _displaytransform_DRT_apply(sampleColor);
            // Three samples of bootstrap weight keep a newly exposed ray
            // responsive without trusting one jitter phase as the whole pixel.
            float gain = 1.0 / min(float(samples) + 4.0, 64.0);
            samples = min(samples + 1u, 63u);
            return displayMixOutputs(initial, sampleColor.rgb, gain);
        }
        vec3 error = abs(current - prior.rgb);
        float agreement = clamp((90.0 / 255.0 - max(error.r, max(error.g, error.b))) / (55.0 / 255.0), 0.0, 1.0);
        return mix(current, prior.rgb, agreement * 0.85);
    }
    float oldDepth = temporal_depth(temporal_previousState(nearest).x);
    if (commonMotion < 0.999 && abs(oldDepth - depth) > max(0.04, -depth * 0.04)) {
        // Test the competing rigid motion. A translating near occluder and
        // the sky behind it cannot borrow each other's old screen position.
        vec4 alternate = vec4(oldRay, 0.0);
        if (oldDepth > -65535.0) alternate = coord_viewCurrToPrev(vec4(ray * -oldDepth, 1.0), false);
        vec4 other = global_prevCamProj * alternate;
        if (other.w <= 0.0 || length((other.xy / other.w - clip.xy / clip.w) * (0.5 * uval_mainImageSize)) > 0.65) return current;
    }
    // Use the higher-contrast history kernel only on a supported leaf interior.
    // In a mixed footprint its extra negative weight amplifies phase changes at real holes.
    float tangent = (radiance >> 31u) != 0u && (coverage <= 0.0 || coverage >= 0.95) ? 1.0 : 0.5;
    tangent = mix(tangent, 0.92, commonMotion);
    vec4 wx = temporal_cubicWeights(fract(q.x), tangent);
    vec4 wy = temporal_cubicWeights(fract(q.y), tangent);
    vec3 lo = prior.rgb, hi = prior.rgb, sum = vec3(0.0);
    float mass = 0.0;
    // Predict the previous image at the position of the incoming ray. Its
    // offset from the output center matters most at half resolution.
    vec3 atRay = vec3(0.0);
    float rayMass = 0.0;
    vec2 rayPhase = fract(q) + offset;
    for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        vec4 tap = history_temporalAppearance_fetch(base + ivec2(x-1,y-1));
        if (tap.a == 0.0 || (temporal_appearancePayload(tap.a) >> 6u) != (priorTag >> 6u)) continue;
        float w = wx[x] * wy[y];
        sum += w * tap.rgb;
        mass += w;
        vec2 tent = max(vec2(1.0) - abs(vec2(x - 1, y - 1) - rayPhase), vec2(0.0));
        float rayWeight = tent.x * tent.y;
        atRay += rayWeight * tap.rgb;
        rayMass += rayWeight;
        if (x >= 1 && x <= 2 && y >= 1 && y <= 2) {
            lo = min(lo, tap.rgb);
            hi = max(hi, tap.rgb);
        }
    }
    vec3 filtered = clamp(sum / max(mass, 0.01), lo, hi);
    float support = smoothstep(0.45, 0.95, mass);
    // On a translating silhouette, taps on the foreground can survive the
    // depth test as the newly visible background begins contributing.
    vec3 error = abs(current - filtered);
    float change = max(error.r, max(error.g, error.b));
    if ((observedRay >> 31u) != 0u) {
        vec2 footprint = max(vec2(1.0) - abs(offset), vec2(0.0));
        float weight = footprint.x * footprint.y;
        // The phase-weighted radiance pass certifies at least eight cutout
        // taps on a moving footprint. Only these interiors get extended
        // transport; holes keep their independent coverage reconstruction.
        float interior = (radiance >> 31u) != 0u
            ? (coverage > 0.0 ? smoothstep(0.9, 1.0, coverage) : 1.0) : 0.0;
        if (weight > 0.0 && rayMass > 0.90) {
            vec3 scene = temporal_unpackRadiance(observedRay) * exp2(global_aeData.cameraEV) + bloom;
            vec4 observation = vec4(post_applyPurkinje(scene), 1.0);
            _displaytransform_DRT_apply(observation);
            // Inject only the innovation at the sampled location. Adding the
            // entire point to the center would smear a translating leaf edge.
            vec3 residual = observation.rgb - atRay / rayMass;
            float gain = 0.20 * min(2.0, uval_mainImageSize.x / uval_renderImageSize.x);
            // A ray predicts a bilinear combination of output pixels. A
            // centered ray has unit squared weight; between four centers
            // each prediction uses a quarter of their sum. Normalize part
            // of that loss where all four samples describe the leaf.
            vec2 phase = fract(offset);
            vec2 squareMass = phase * phase + (1.0 - phase) * (1.0 - phase);
            gain /= mix(1.0, squareMass.x * squareMass.y, 0.35 * interior);
            gain *= mix(1.0, 0.55, commonMotion);
            filtered = clamp(filtered + gain * weight * residual, min(lo, observation.rgb), max(hi, observation.rgb));
        }
        float retention = 0.82 * clamp(1.0 - change / 0.55, 0.0, 1.0);
        float matchedRetention = 0.985 * clamp((0.56 - change) / 0.31, 0.0, 1.0);
        float historyWeight = mix(retention, matchedRetention, 0.70 * interior);
        // A jitter phase can see the backing instead of a leaf while both
        // share one motion. The point residual above updates the mixture at
        // its measured location; a fresh spatial blend aliases the phase.
        historyWeight = mix(historyWeight, 0.975 * (1.0 - smoothstep(0.32, 0.65, change)), commonMotion);
        return mix(current, filtered, support * historyWeight);
    }
    float agreement = clamp((118.0 / 255.0 - change) / (72.0 / 255.0), 0.0, 1.0);
    vec4 skyClip = global_prevCamProj * vec4(oldRay, 0.0);
    vec2 parallax = (clip.xy / clip.w - skyClip.xy / max(skyClip.w, 1e-5)) * (0.5 * uval_mainImageSize);
    // At a translating near canopy, the old mixture covers different background.
    float retention = 0.85 * (1.0 - 0.55 * clamp(length(parallax) - 0.5, 0.0, 1.0));
    return mix(current, filtered, support * agreement * retention);
}
#endif
