#extension GL_KHR_shader_subgroup_ballot : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable

#define GLOBAL_DATA_MODIFIER buffer

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(1.0, 1.0);

#include "/techniques/debug/DebugOutput.glsl"
#include "/techniques/displaytransform/DRT.glsl"
#include "/util/Colors.glsl"
#include "/util/Coords.glsl"
#include "/util/FullScreenComp.glsl"

layout(rgba16f) restrict uniform image2D uimg_main;

#ifdef SETTING_TAA
#include "/techniques/temporal/History.glsl"
#include "/techniques/temporal/Coverage.glsl"

#include "/techniques/temporal/Appearance.glsl"
#include "/techniques/temporal/CoveredRadiance.glsl"

vec3 temporal_sharpen(ivec2 pixel, vec3 exposedMean, vec4 centerEdge) {
    vec3 center = temporal_currentColor(pixel).rgb;
    uvec2 state = temporal_currentState(pixel);
    float depth = temporal_depth(state.x);
    vec2 moment = temporal_unpackState(state.y).normal * temporal_shapeMoment(state.x);
    vec3 minColor = center;
    vec3 maxColor = center;
    vec3 residual = vec3(0.0);
    float weightSum = 0.0;
    for (int tap = 0; tap < 4; ++tap) {
        int direction = (tap & 1) * 2 - 1;
        ivec2 offset = tap < 2 ? ivec2(direction, 0) : ivec2(0, direction);
        ivec2 neighborPixel = clamp(pixel + offset, ivec2(0), uval_mainImageSizeI - 1);
        uvec2 neighborState = temporal_currentState(neighborPixel);
        if (abs(temporal_depth(neighborState.x) - depth) > max(0.03, -0.015 * depth)) continue;
        vec4 neighborEdge = temporal_currentEdge(neighborPixel);
        vec2 neighborMoment = temporal_unpackState(neighborState.y).normal * temporal_shapeMoment(neighborState.x);
        vec3 neighbor = temporal_currentColor(neighborPixel).rgb;
        if (centerEdge.a != 0.0 || neighborEdge.a != 0.0) {
            if (dot(moment, neighborMoment) <= 0.0005 || centerEdge.a * neighborEdge.a <= 0.0) continue;
            neighbor -= (abs(neighborEdge.a) - abs(centerEdge.a)) * centerEdge.rgb;
        }
        minColor = min(minColor, neighbor);
        maxColor = max(maxColor, neighbor);
        residual += center - neighbor;
        weightSum += 1.0;
    }
    float gain = 0.25 * SETTING_TAA_CAS_SHARPNESS;
    vec3 detail = residual * (gain / max(1.0, weightSum));
    detail = clamp(detail, (minColor - center) * 0.25, (maxColor - center) * 0.25);
    return clamp(exposedMean + detail * exp2(global_aeData.cameraEV), 0.0, FP16_MAX);
}
#endif

#ifdef SETTING_BLOOM
/*const*/
#define BLOOM_PASS 1
/*const*/
#include "/techniques/Bloom.glsl"
#endif

vec3 post_applyPurkinje(vec3 hdrColor) {
    #ifdef SETTING_PURKINJE_EFFECT
    // https://www.desmos.com/calculator/dvpjm8jrmx
    const vec3 ROD_RESPONSE = vec3(0.05, 0.562, 0.604);
    const vec3 SCOPTIC_BASE_COLOR = vec3(SETTING_PURKINJE_EFFECT_CR, SETTING_PURKINJE_EFFECT_CG, SETTING_PURKINJE_EFFECT_CB);
    const float EPSILON = 1e-11;
    float luminance = colors_colorspaces_luma(COLORS_WORKING_COLORSPACE, hdrColor);
    float rodLuminance = dot(hdrColor, ROD_RESPONSE);
    vec3 scopticColor = SCOPTIC_BASE_COLOR * rodLuminance;
    float scopticLuminance = colors_colorspaces_luma(COLORS_WORKING_COLORSPACE, scopticColor);
    float mesopicFactor = log2(luminance * 1000.0);
    mesopicFactor = linearStep(SETTING_PURKINJE_EFFECT_MIN_LUM, SETTING_PURKINJE_EFFECT_MAX_LUM, mesopicFactor);
    scopticColor *= luminance / max(scopticLuminance, EPSILON);
    return mix(scopticColor, hdrColor, saturate(mesopicFactor + float(scopticLuminance <= EPSILON)));
    #else
    return hdrColor;
    #endif
}

void main() {

    bool valid = all(lessThan(texelPos, uval_mainImageSizeI));
    vec4 outputColor = vec4(0.0);

    if (valid) {
        outputColor = texelFetch(usam_main, texelPos, 0);

        #ifdef SETTING_TAA
        vec4 edge = temporal_currentEdge(texelPos);
        vec3 sceneContrast = temporal_unpackContrast(transient_temporalContrast_fetch(texelPos).x);
        uvec2 surface = temporal_currentState(texelPos);
        bool appearance = SETTING_DEBUG_OUTPUT == 0 && (surface.x & 3u) == 1u;
        ivec2 renderPixel = render_fromOutputPixel(texelPos);
        uint material = texelFetch(usam_gbufferSolidData2, renderPixel, 0).r;
        appearance = appearance && (material & ((1u << 24u) | (1u << 27u))) == 0u &&
            texelFetch(usam_overlays, renderPixel, 0).a == 0.0;
        if (SETTING_TAA_CAS_SHARPNESS > 0.0) {
            outputColor.rgb = temporal_sharpen(texelPos, outputColor.rgb, edge);
        }
        #endif

        #if defined(SETTING_TAA) && SETTING_DEBUG_OUTPUT == 0
        uint radiance = SETTING_TEMPORAL_RENDER_SCALE < 100 ? temporal_currentRadiance(texelPos) : 0u;
        float radianceWeight = 0.0;
        if (appearance && (radiance >> 31u) != 0u) {
            radianceWeight = (surface.x & TEMPORAL_CUTOUT_LAYER) != 0u ? smoothstep(0.90, 1.0, edge.a) : 1.0;
            // The display history retains fine structure under a rotation. A
            // translating foreground crossing an output pixel benefits from
            // the separately accumulated, phase-weighted radiance instead.
            vec2 uv = (vec2(texelPos) + 0.5) * uval_mainImageSizeRcp;
            radianceWeight *= smoothstep(0.5, 1.5, temporal_translationParallax(uv, temporal_depth(surface.x)));
            outputColor.rgb = mix(outputColor.rgb, temporal_unpackRadiance(radiance) * exp2(global_aeData.cameraEV), radianceWeight);
        }
        #else
        const float radianceWeight = 0.0;
        #endif

        #ifdef SETTING_BLOOM
        // The eight levels are averaged. Keep the former default 8/128 blend.
        float bloomIntensity = SETTING_BLOOM_INTENSITY - 4.0;
        if (isEyeInWater == 1) {
            bloomIntensity += SETTING_BLOOM_UNDERWATER_BOOST;
        }
        vec3 glow = bloom_filterPixel(texelPos);
        #if SETTING_BLOOM_SHAPE != 0
        vec2 shapeSize = vec2(global_mipmapTileCeilPadded[1].zw);
        vec2 shapeTexel = clamp((vec2(texelPos) + 0.5) * 0.5, vec2(0.5), shapeSize - 0.5);
        glow += transient_bloomShape_sample(shapeTexel * uval_mainImageSizeRcp).rgb;
        #endif
        outputColor.rgb += glow * exp2(bloomIntensity);
        #endif

        #if SETTING_DEBUG_OUTPUT == 3
        debugOutput(texelPos, outputColor);
        #endif

        #if defined(AP_HDR_OUTPUT) && SETTING_DRT_TYPE == 0 && defined(SETTING_TAA) && SETTING_DEBUG_OUTPUT != 3
        vec3 backgroundScene = outputColor.rgb;
        vec3 foregroundScene = vec3(0.0);
        float visibleCoverage = 0.0;
        int layerCount = 1;
        float coverage = abs(edge.a);
        if (radianceWeight < 0.999 && coverage > 0.0 && coverage < 1.0 && any(notEqual(sceneContrast, vec3(0.0)))) {
            vec3 exposedContrast = sceneContrast * exp2(global_aeData.cameraEV);
            backgroundScene = max(outputColor.rgb - coverage * exposedContrast, 0.0);
            foregroundScene = max(outputColor.rgb + (1.0 - coverage) * exposedContrast, 0.0);
            visibleCoverage = temporal_visibleSkyCoverage(texelPos, surface, coverage);
            layerCount = 2;
        }

        vec3 gradedColor = vec3(0.0);
        for (int layer = 0; layer < layerCount; ++layer) {
            vec3 scene = layer == 0 ? backgroundScene : foregroundScene;
            vec3 gradedLayer = displayGraded(post_applyPurkinje(scene));
            gradedColor = layer == 0 ? gradedLayer : mix(gradedColor, gradedLayer, visibleCoverage);
        }
        outputColor.rgb = displayEncodeHDR(gradedColor);
        #else
        #if defined(SETTING_TAA) && SETTING_DEBUG_OUTPUT != 3
        float coverage = abs(edge.a);
        if (radianceWeight < 0.999 && coverage > 0.0 && coverage < 1.0 && any(notEqual(sceneContrast, vec3(0.0)))) {
            vec3 exposedContrast = sceneContrast * exp2(global_aeData.cameraEV);
            vec3 background = post_applyPurkinje(max(outputColor.rgb - coverage * exposedContrast, 0.0));
            vec3 foreground = post_applyPurkinje(max(outputColor.rgb + (1.0 - coverage) * exposedContrast, 0.0));
            float visibleCoverage = temporal_visibleSkyCoverage(texelPos, surface, coverage);
            outputColor.rgb = displayCoverage(background, foreground, visibleCoverage);
        } else
        #endif
        {
            outputColor.rgb = post_applyPurkinje(outputColor.rgb);
            _displaytransform_DRT_apply(outputColor);
        }
        #endif
        #if defined(SETTING_TAA) && SETTING_DEBUG_OUTPUT == 0
        bool moving = false;
        if (appearance) {
            if (radianceWeight == 1.0) {
                moving = true;
            } else {
                vec3 history = temporal_transportAppearance(texelPos, temporal_depth(surface.x), outputColor.rgb, moving);
                outputColor.rgb = mix(history, outputColor.rgb, radianceWeight);
            }
        }
        outputColor.a = appearance ? (moving ? -1.0 : 1.0) * (64.0 + global_aeData.cameraEV) : 0.0;
        #endif
        imageStore(uimg_main, texelPos, outputColor);
    }
}
