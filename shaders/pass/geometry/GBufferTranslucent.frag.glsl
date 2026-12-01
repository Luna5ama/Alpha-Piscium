/*
    References:
        [GIL23] Risser, Eric et.al. "Faster Relief Mapping Using the Secant Method". 2011.
            https://doi.org/10.1080/2151237X.2007.10129244
*/

#extension GL_KHR_shader_subgroup_vote : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable

ivec2 texelPos;
#include "/util/Colors.glsl"
#include "/util/Dither.glsl"
#include "/util/Translucent.glsl"
#include "/util/HardcodedPBR.glsl"
#include "/util/MaterialIDConst.glsl"
#include "/techniques/Lighting.glsl"
#include "/techniques/textile/CSR32F.glsl"
#include "/techniques/WaterWave.glsl"

layout(r32i) uniform iimage2D uimg_csr32f;

uniform sampler2D gtexture;
uniform sampler2D normals;
uniform sampler2D specular;

#ifdef SETTING_TBN_PACKING
flat in uint frag_worldTN;
#else
in vec3 frag_worldTangent;
in vec3 frag_worldNormal;// 11 + 11 + 10 = 32 bits
#endif

in vec4 frag_colorMul;
in vec2 frag_texCoord;
in vec2 frag_lmCoord;
flat in uint frag_materialID;

flat in uint frag_midBlock;
in vec3 frag_offsetToCenter;

float frag_viewZ = -rcp(gl_FragCoord.w);
uint materialID = 0u;
bool isWater = false;
vec3 viewPos = vec3(0.0);
float zOffset = 0.0;

#ifdef GBUFFER_PASS_HAND
/* RENDERTARGETS:22,23,24,25 */
uniform sampler2D colortex21;
layout(location = 3) out float handViewZ;
#else
/* RENDERTARGETS:11,12,14 */
#endif
layout(location = 0) out uvec4 rt_gbufferSolidData1;
layout(location = 1) out uvec4 rt_gbufferSolidData2;
layout(location = 2) out vec4 rt_translucentColor;

vec4 processAlbedo() {
    vec4 albedo = frag_colorMul;
    if (!isWater) {
        #ifdef SETTING_SCREENSHOT_MODE
        albedo *= textureLod(gtexture, frag_texCoord, 0.0);
        #else
        albedo *= texture(gtexture, frag_texCoord);
        #endif
    }
    #ifdef SETTING_DEBUG_WHITE_WORLD
    return vec4(1.0);
    #else
    return albedo;
    #endif
}

GBufferData processOutput() {
    float bitangentSignF = float(bitfieldExtract(frag_materialID, 30, 1)) * 2.0 - 1.0;

    vec3 geomWorldNormal;
    vec3 geomWorldTangent;
    #ifdef SETTING_TBN_PACKING
    nzpacking_unpackNormalOct16(frag_worldTN, geomWorldNormal, geomWorldTangent);
    #else
    geomWorldNormal = frag_worldNormal;
    geomWorldTangent = frag_worldTangent;
    #endif

    vec3 geomViewNormal = coords_dir_worldToView(geomWorldNormal);
    vec3 geomViewTangent = coords_dir_worldToView(geomWorldTangent);

    #ifdef GBUFFER_PASS_DH
    const vec3 X_VECTOR = vec3(1.0, 0.0, 0.0);
    const vec3 Y_VECTOR = vec3(0.0, 1.0, 0.0);
    const vec3 Z_VECTOR = vec3(0.0, 0.0, 1.0);

    vec4 xData = vec4(X_VECTOR, abs(dot(geomWorldNormal, X_VECTOR)));
    vec4 yData = vec4(Y_VECTOR, abs(dot(geomWorldNormal, Y_VECTOR)));
    vec4 zData = vec4(Z_VECTOR, abs(dot(geomWorldNormal, Z_VECTOR)));

    vec4 tangentVecData = xData;
    tangentVecData = yData.w < tangentVecData.w ? yData : tangentVecData;
    tangentVecData = zData.w < tangentVecData.w ? zData : tangentVecData;
    vec3 geomViewBitangent = normalize(cross(geomViewTangent, geomViewNormal));
    bitangentSignF = 1.0;
    #else
    vec3 geomViewBitangent = normalize(cross(geomViewTangent, geomViewNormal) * bitangentSignF);
    #endif

    GBufferData gData = gbufferData_init();
    gData.geomNormal = geomViewNormal;
    gData.geomTangent = geomViewTangent;
    gData.bitangentSign = int(bitangentSignF);

    float noiseIGN = rand_IGN(texelPos, frameCounter);

    #ifdef DISTANT_HORIZONS
    #ifndef GBUFFER_PASS_DH
    float edgeFactor = linearStep(min(far * 0.75, far - 24.0), far, length(viewPos));
//    if (noiseIGN < edgeFactor) {
//        discard;
//    }
    #endif
    #endif

    #ifdef SETTING_SCREENSHOT_MODE
    vec4 normalSample = textureLod(normals, frag_texCoord, 0.0);
    vec4 specularSample = textureLod(specular, frag_texCoord, 0.0);
    #else
    vec4 normalSample = texture(normals, frag_texCoord);
    vec4 specularSample = texture(specular, frag_texCoord);
    #endif

    #ifdef GBUFFER_PASS_DH
    specularSample.x = 232.0 / 255.0;
    #endif

    gData.pbrSpecular = specularSample;
    gData.lmCoord.y *= normalSample.b;

    const float _1o255 = 1.0 / 255.0;
    float emissiveS = linearStep(_1o255, 1.0, specularSample.a);
    emissiveS *= float(specularSample.a < 1.0);

    gData.pbrSpecular.a = emissiveS;

    #if !defined(SETTING_NORMAL_MAPPING)
    gData.normal = geomViewNormal;
    #else
    mat3 tbn = mat3(geomViewTangent, geomViewBitangent, geomViewNormal);
    vec3 tangentNormal;

    if (isWater) {
        vec3 scenePos = coords_pos_viewToWorld(viewPos, gbufferModelViewInverse);
        vec3 waveWorldPos = (scenePos + cameraPosition) * WAVE_POS_BASE;

        vec3 viewDir = normalize(-viewPos);

        float NDotV = dot(geomViewNormal, viewDir);

        #ifdef SETTING_WATER_PARALLAX
        // Only apply water parallax to upward facing water surfaces

        const float UP_DIR_COS_EPSILON = 0.001;

        if (dot(geomViewNormal, uval_upDirView) > UP_DIR_COS_EPSILON) {
            const uint PARALLAX_LINEAR_STEPS = uint(SETTING_WATER_PARALLAX_LINEAR_STEPS);
            const uint PARALLAX_SECANT_STEPS = uint(SETTING_WATER_PARALLAX_SECANT_STEPS);
            const float PARALLAX_STRENGTH = float(SETTING_WATER_PARALLAX_STRENGTH) / 0.83;

            vec3 rayVector = scenePos / abs(scenePos.y);// y = +-1 now
            float rayVectorLength = length(rayVector);
            vec3 rayDir = rayVector / rayVectorLength;

            const float MAX_WAVE_HEIGHT = -rcp(0.83);

            vec2 prevXY = vec2(0.0, 1.0);

            for (uint i = 0u; i < PARALLAX_LINEAR_STEPS; i++) {
                float fi = float(i) / float(PARALLAX_LINEAR_STEPS - 1);
                fi = 1.0 - pow3(1.0 - fi);
                fi *= rayVectorLength;
                vec3 sampleDelta = rayDir * fi;

                vec3 samplePos = waveWorldPos + sampleDelta * WAVE_POS_BASE * PARALLAX_STRENGTH;
                samplePos.y = waveWorldPos.y;
                float sampleHeight = saturate(waveHeight(samplePos, false) * MAX_WAVE_HEIGHT);
                float currHeight = 1.0 + sampleDelta.y;


                if (currHeight <= sampleHeight) {
                    vec2 xy1 = prevXY;
                    vec2 xy2 = vec2(fi, currHeight - sampleHeight);
                    float viewSlope = rayDir.y;
                    vec2 secantBound = vec2(prevXY.x, fi);
                    for (uint j = 0u; j < 2; j++) {
                        float x3 = xy2.x - xy2.y * (xy2.x - xy1.x) / (xy2.y - xy1.y);
                        fi = x3;

                        vec3 sampleDelta = rayDir * x3;
                        float intDepth = 1.0 + sampleDelta.y;

                        samplePos = waveWorldPos;
                        samplePos.xz += sampleDelta.xz * (WAVE_POS_BASE * PARALLAX_STRENGTH);
                        float sampleHeight = saturate(waveHeight(samplePos, false) * MAX_WAVE_HEIGHT);
                        float depthDiff = intDepth - sampleHeight;

                        if (depthDiff < 0.01) break;

                        xy1 = xy2;
                        xy2 = vec2(x3, depthDiff);
                    }

                    waveWorldPos = samplePos;
                    zOffset = fi * PARALLAX_STRENGTH * 0.5 + 0.4 / rayDir.y;
                    break;
                }

                prevXY = vec2(fi, currHeight - sampleHeight);
            }
        }
        #endif

        const float NORMAL_EPS = 0.1;
        const float NORMAL_WEIGHT = SETTING_WATER_NORMAL_SCALE;
        float waveHeightC = waveHeight(waveWorldPos, true);


        float waveOffset  = NORMAL_EPS * WAVE_POS_BASE;
        vec3 offsetTangentX = coords_dir_viewToWorld(geomViewTangent) * waveOffset;
        float waveHeightX = waveHeight(waveWorldPos + offsetTangentX, true);
        vec3 offsetTangentY = coords_dir_viewToWorld(geomViewBitangent) * waveOffset;
        float waveHeightZ = waveHeight(waveWorldPos + offsetTangentY, true);
        vec3 waveNormal = vec3(
            waveHeightX,
            waveHeightZ,
            NORMAL_EPS
        );
        waveNormal.xy -= waveHeightC;
        waveNormal.xy *= NORMAL_WEIGHT;
        tangentNormal = waveNormal;
    } else {
        tangentNormal.xy = normalSample.rg * 2.0 - 1.0;
        tangentNormal.z = sqrt(saturate(1.0 - dot(tangentNormal.xy, tangentNormal.xy)));
        tangentNormal.xy *= exp2(SETTING_NORMAL_MAPPING_STRENGTH);
    }

    tangentNormal = normalize(tangentNormal);

    gData.normal = normalize(tbn * tangentNormal);
    #endif

    gData.lmCoord = frag_lmCoord;
    gData.materialID = materialID;

    gData.lmCoord = dither_u8(gData.lmCoord, noiseIGN);

    return gData;
}

float calculateRayBoxIntersection(vec3 p, vec3 d, vec3 halfSize) {
    const float LARGE = FLT_MAX;
    const float UPPER_BOUND = 3.4641016151; // Max diagonal length of a 2x2x2 box
    const float EPS = 1e-6;
    float tExit = LARGE;

    uvec3 notZeroCond = uvec3(greaterThan(abs(d), vec3(EPS)));
    vec3 t1 = (halfSize - p) / d;
    t1 = mix(vec3(LARGE), t1, bvec3(notZeroCond & uvec3(greaterThan(t1, vec3(0.0)))));
    tExit = min(tExit, mmin3(t1));

    vec3 t2 = (-halfSize - p) / d;
    t2 = mix(vec3(LARGE), t2, bvec3(notZeroCond & uvec3(greaterThan(t2, vec3(0.0)))));
    tExit = min(tExit, mmin3(t2));

    return tExit < UPPER_BOUND ? tExit : 0.0;
}

void main() {
    if (any(greaterThanEqual(gl_FragCoord.xy, uval_renderImageSize))) discard;
    texelPos = ivec2(gl_FragCoord.xy);
    materialID = bitfieldExtract(frag_materialID, 0, 16);
    isWater = materialID == MATERIAL_ID_WATER;

    vec2 screenPos = gl_FragCoord.xy * uval_renderImageSizeRcp;
    viewPos = coords_toViewCoord(screenPos, frag_viewZ, global_camProjInverse);

    #ifdef GBUFFER_PASS_HAND
    float solidViewZ = texelFetch(colortex21, texelPos, 0).r;
    if (solidViewZ == 0.0) solidViewZ = -65536.0;
    #else
    float solidViewZ = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).r;
    #endif
    if (solidViewZ > frag_viewZ) {
        discard;
    }

    gl_FragDepth = 0.0;
    vec4 inputAlbedo = processAlbedo();

    if (inputAlbedo.a < alphaTestRef) {
        discard;
    }

    lighting_gData = processOutput();

    vec4 transmittanceV = translucent_albedoToTransmittance(inputAlbedo, materialID);
    lighting_gData.albedo = transmittanceV.rgb;
    rt_translucentColor = transmittanceV;

    #ifdef GBUFFER_PASS_HAND
    handViewZ = frag_viewZ;
    lighting_gData.isHand = true;
    lighting_gData.temporalReactive = true;
    lighting_gData.albedo = inputAlbedo.rgb;
    rt_translucentColor = vec4(transmittanceV.rgb * (1.0 - transmittanceV.a), 1.0 - inputAlbedo.a);
    #else
    ivec2 farDepthTexelPos = texelPos;
    ivec2 nearDepthTexelPos = texelPos;
    if (isWater) {
        nearDepthTexelPos = csr32f_tile1_texelToTexel(nearDepthTexelPos);
        farDepthTexelPos = csr32f_tile2_texelToTexel(farDepthTexelPos);
    } else {
        nearDepthTexelPos = csr32f_tile3_texelToTexel(nearDepthTexelPos);
        farDepthTexelPos = csr32f_tile4_texelToTexel(farDepthTexelPos);
    }

    float offsetViewZ = frag_viewZ;
    offsetViewZ -= clamp(zOffset, -16.0, 16.0);
    imageAtomicMin(uimg_csr32f, nearDepthTexelPos, floatBitsToInt(-offsetViewZ));
    vec4 midBlockDecoded = unpackUnorm4x8(frag_midBlock);
    if (!isWater) {
        vec3 rayDir = coords_dir_viewToWorld(normalize(viewPos));
        vec3 p = frag_offsetToCenter;
        vec3 halfSize = midBlockDecoded.xyz * 2.0;
        offsetViewZ -= max(calculateRayBoxIntersection(p, rayDir, halfSize), 0.1);
    }
    imageAtomicMax(uimg_csr32f, farDepthTexelPos, floatBitsToInt(-offsetViewZ));

    #endif
    gbufferData1_pack(rt_gbufferSolidData1, lighting_gData);
    gbufferData2_pack(rt_gbufferSolidData2, lighting_gData);
}
