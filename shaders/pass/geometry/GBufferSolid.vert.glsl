#include "/util/Math.glsl"
#include "/util/Coords.glsl"
#include "/util/NZPacking.glsl"

#ifdef GBUFFER_PASS_MATERIAL_ID
in vec2 mc_Entity;
#endif

in vec4 at_tangent;

#if defined(GBUFFER_PASS_STEEP_PARALLAX) && defined(SETTING_NORMAL_MAPPING) && SETTING_PARALLAX_MODE != 0
in vec2 mc_midTexCoord;
in vec4 at_midBlock;
out vec2 frag_blockUV;
flat out vec4 frag_quadBounds;
#endif

#ifdef SETTING_TBN_PACKING
out uint frag_worldTN;
#else
out vec3 frag_worldTangent;
out vec3 frag_worldNormal;// 11 + 11 + 10 = 32 bits
#endif

out vec3 frag_colorMul; // 8 x 4 = 32 bits
out vec2 frag_texCoord; // 16 x 2 = 32 bits
out vec2 frag_lmCoord; // 8 x 2 = 16 bits
out uint frag_materialID; // 16 x 1 = 16 bits
#ifdef GBUFFER_PASS_DH
out float frag_emissiveOverride;
#endif

void main() {
    gl_Position = global_taaJitterMat * ftransform();
    gl_Position.xy = gl_Position.xy * uval_renderToOutputUV + (uval_renderToOutputUV - 1.0) * gl_Position.w;

    vec3 viewNormal = gl_NormalMatrix * normalize(gl_Normal.xyz);
    vec3 viewTangent = gl_NormalMatrix * normalize(at_tangent.xyz);
    vec3 worldNormal = coords_dir_viewToWorld(viewNormal);
    vec3 worldTangent = coords_dir_viewToWorld(viewTangent);
    #ifdef SETTING_TBN_PACKING
    nzpacking_packNormalOct16(frag_worldTN, worldNormal, worldTangent);
    #else
    frag_worldTangent = worldTangent;
    frag_worldNormal = worldNormal;
    #endif

    frag_texCoord = (gl_TextureMatrix[0] * gl_MultiTexCoord0).xy;
    #if defined(GBUFFER_PASS_STEEP_PARALLAX) && defined(SETTING_NORMAL_MAPPING) && SETTING_PARALLAX_MODE != 0
    vec2 quadCenter = (gl_TextureMatrix[0] * vec4(mc_midTexCoord, 0.0, 1.0)).xy;
    vec2 quadHalfSize = abs(frag_texCoord - quadCenter);
    frag_quadBounds = vec4(quadCenter - quadHalfSize, quadCenter + quadHalfSize);

    // Iris stores the offset from this vertex to the block centre in 1/64 blocks.
    vec3 localPos = -at_midBlock.xyz / 64.0;
    vec3 tangent = round(at_tangent.xyz);
    vec3 bitangent = cross(tangent, round(gl_Normal.xyz)) * sign(at_tangent.w);
    frag_blockUV = vec2(dot(localPos, tangent), dot(localPos, bitangent)) + 0.5;
    #endif
    frag_lmCoord = (gl_TextureMatrix[1] * gl_MultiTexCoord1).xy;
    frag_lmCoord.x = linearStep(0.0625, 0.96875, frag_lmCoord.x);
    frag_lmCoord.y = linearStep(0.125, 0.73438, frag_lmCoord.y);
    frag_colorMul = gl_Color.rgb;
    #ifdef GBUFFER_PASS_DH
    frag_emissiveOverride = 0.0;
    if (dhMaterialId == DH_BLOCK_LAVA) {
        frag_emissiveOverride = 1.0;
    }
    if (dhMaterialId == DH_BLOCK_ILLUMINATED) {
        frag_emissiveOverride = 0.8;
    }
    #endif

    #ifdef GBUFFER_PASS_MATERIAL_ID
    frag_materialID = uint(int(mc_Entity.x)) & 0xFFFFu;
    #else
    frag_materialID = 65535u;
    #endif

    frag_materialID = bitfieldInsert(frag_materialID, uint(at_tangent.w >= 0.0), 30, 1);
}
