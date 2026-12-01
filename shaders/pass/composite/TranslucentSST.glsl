layout(local_size_x = 16, local_size_y = 16) in;
#define MATERIAL_TRANSLUCENT a

#include "/techniques/atmospherics/air/lut/API.glsl"
#include "/techniques/gi/HybridSurface.glsl"
#include "/techniques/gi/VoxelHitLighting.glsl"
#include "/techniques/gi/Irradiance.glsl"
#include "/techniques/atmospherics/water/Constants.glsl"
#include "/techniques/textile/CSR32F.glsl"
#include "/util/Celestial.glsl"
#include "/util/FullScreenComp.glsl"
#include "/util/GBufferData.glsl"
#include "/util/Material.glsl"
#include "/util/MaterialIDConst.glsl"
#include "/util/Fresnel.glsl"
#include "/util/BSDF.glsl"

const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);

layout(rgba16f) uniform restrict writeonly image2D uimg_rgba16f;

// A second water layer can be visible behind glass. Use its measured
// elevation only if the projected crossing also samples that water interface.
float translucent_waterLength(vec3 p, vec3 d, vec3 worldPos, vec3 dir, float t,
                              bool startsInWater, float waterY, out bool endsInWater) {
    endsInWater = startsInWater;
    float lengthInWater = startsInWater ? t : 0.0;
    if (waterY == GI_RAY_END || abs(dir.y) < 1e-5) return lengthInWater;
    float crossT = (waterY - worldPos.y) / dir.y;
    if (crossT <= 0.01 || crossT >= t || (dir.y > 0.0) != startsInWater) return lengthInWater;
    vec3 crossing = fma(d, vec3(crossT), p);
    if (crossing.z >= -nearPlane) return lengthInWater;
    ivec2 texel = ivec2(floor(gi_rasterPos(crossing).xy));
    if (any(lessThan(texel, ivec2(0))) || any(greaterThanEqual(texel, uval_renderImageSizeI))) return lengthInWater;
    float waterZ = -texelFetch(usam_csr32f, csr32f_tile1_texelToTexel(texel), 0).r;
    if (waterZ <= -65536.0) return lengthInWater;
    vec3 sampled = gi_screenSurface(texel, waterZ);
    float sampledY = (gbufferModelViewInverse * vec4(sampled, 1.0)).y + cameraPosition.y;
    if (abs(sampledY - waterY) > 0.05) return lengthInWater;
    endsInWater = !startsInWater;
    return startsInWater ? crossT : t - crossT;
}

vec3 translucent_trace(vec3 p, vec3 d, float skyLight, bool inWater, float waterY, ivec3 emittingCell, uint emittingMaterial) {
    vec3 dir = coords_dir_viewToWorld(d);
    vec3 worldPos = coords_pos_viewToWorld(p, gbufferModelViewInverse) + cameraPosition;
    float t;
    ivec2 pixel;
    VoxelHit hit;
    int status = gi_traceSurface(p, d, worldPos, dir, true, emittingCell, emittingMaterial, t, pixel, hit);
    if (status == GI_SCREEN_EXHAUSTED) return vec3(0.0);

    bool endsInWater;
    float waterLength = translucent_waterLength(p, d, worldPos, dir, t, inWater, waterY, endsInWater);
    vec3 light = vec3(0.0);
    if (status == GI_SCREEN_CLEAR) {
        if (!endsInWater) light = gi_environmentRadiance(skyLight, dir);
    } else if (pixel.x >= 0) {
        // Integer render texel, same owner as the tested depth/plane.
        GBufferData data = gbufferData_init();
        gbufferData1_unpack(texelFetch(usam_gbufferSolidData1, pixel, 0), data);
        if (dot(data.geomNormal, -d) > 0.0) {
            light = transient_translucentHitRadiance_fetch(pixel).rgb;
        } else {
            gbufferData2_unpack(texelFetch(usam_gbufferSolidData2, pixel, 0), data);
            light = material_decode(data, false).emissive;
        }
    } else {
        voxel_SurfaceData surface = voxel_sampleVoxelSurface(hit, 0.0);
        if (surface.valid) {
            vec3 indirect;
            gi_voxelCacheLight(-dir, hit.hitPos, hit.normal, hit.normal, hit.materialID,
                surface.material, voxel_faceIndexFromNormal(hit.normal), indirect);
            light = surface.material.emissive + gi_hitDirectLighting(surface.material, hit.hitPos, -dir, hit.normal, hit.normal) + indirect;
        }
    }
    if (waterLength > 0.0) {
        // Homogeneous water with a local sky source. An open submerged ray
        // approaches in-scattering; it never samples sky as an endpoint.
        vec3 extinction = max(WATER_EXTINCTION, vec3(1e-6));
        vec3 transmittance = exp(-extinction * waterLength);
        vec3 waterSource = gi_environmentRadiance(skyLight, vec3(0.0, 1.0, 0.0)) * WATER_SCATTERING / extinction;
        light = mix(waterSource, light, transmittance);
    }
    return clamp(light, 0.0, FP16_MAX);
}

void main() {
    voxel_initShared();
    if (all(lessThan(texelPos, uval_renderImageSizeI))) {
        ivec2 waterNearDepthTexelPos = csr32f_tile1_texelToTexel(texelPos);

        ivec2 translucentNearDepthTexelPos = csr32f_tile3_texelToTexel(texelPos);

        float waterStartViewZ = -texelFetch(usam_csr32f, waterNearDepthTexelPos, 0).r;
        float translucentStartViewZ = -texelFetch(usam_csr32f, translucentNearDepthTexelPos, 0).r;

        float startViewZ = max(translucentStartViewZ, waterStartViewZ);

        float solidViewZ = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).r;

        if (startViewZ > -65536.0 && startViewZ > solidViewZ) {
            vec2 screenPos = coords_texelToUV(texelPos, uval_renderImageSizeRcp) - uval_taaJitterUV;
            vec3 startViewPos = coords_toViewCoord(screenPos, startViewZ, global_camProjInverse);

            GBufferData gData = gbufferData_init();
            gbufferData1_unpack(texelFetch(usam_gbufferTranslucentData1, texelPos, 0), gData);
            gbufferData2_unpack(texelFetch(usam_gbufferTranslucentData2, texelPos, 0), gData);

            Material material = material_decode(gData);
            bool isWater = gData.materialID == MATERIAL_ID_WATER;

            vec3 viewDir = normalize(-startViewPos);

            vec3 localViewDir = normalize(material.tbnInv * viewDir);

            vec2 noiseV = rand_stbnVec2(texelPos, frameCounter);
            vec3 tangentMicroNormal = bsdf_VNDFSphericalCap(localViewDir, vec2(material.roughness), noiseV);
            vec3 microNormal = normalize(material.tbn * tangentMicroNormal);

            vec2 ndcPos = abs(screenPos * 2.0 - 1.0);

            float inWaterDisable = float(isEyeInWater == 1);
            float riorFixWeight = min(max2(ndcPos), 1.0 - pow2(saturate(dot(vec3(0.0, 0.0, 1.0), gData.geomNormal))));
            riorFixWeight = saturate(riorFixWeight - inWaterDisable) * float(isWater);
            float rior = AIR_IOR / mix(material.hardCodedIOR, 1.0, riorFixWeight);
            bool underwater = isEyeInWater == 1;
            if (underwater) rior = isWater ? 1.3333 / AIR_IOR : 1.3333 / material.hardCodedIOR;
            vec3 refIncidentDir = -viewDir;
            vec3 offsetDir = vec3(0.0);
            vec3 refractDir;

            if (underwater && isWater) {
                refractDir = refract(refIncidentDir, microNormal, rior);
            } else if (!isWater)  {
                offsetDir = refract(refIncidentDir, microNormal, rior);
                refractDir = dot(offsetDir, offsetDir) > 0.0 ? refract(offsetDir, gData.geomNormal, rcp(rior)) : vec3(0.0);
            } else {
                #ifdef SETTING_WATER_REFRACT_APPROX
                refractDir = refract(refIncidentDir, (gData.geomNormal - gData.normal), rior);
                #else
                refractDir = refract(refIncidentDir, microNormal, rior);
                float refractFixWeight = pow4(smoothstep(-0.5, 0.5, dot(refractDir, gData.geomNormal)));
                refractDir = mix(refractDir, refract(refIncidentDir, gData.geomNormal, rior), refractFixWeight);
                #endif
            }
            bool totalInternalReflection = dot(refractDir, refractDir) < 1e-8;
            if (!totalInternalReflection) refractDir = normalize(refractDir);

            vec3 reflectDir = reflect(refIncidentDir, microNormal);
            if (dot(reflectDir, gData.geomNormal) < 0.0) {
                reflectDir = reflect(reflectDir, gData.geomNormal);
            }
            if (isWater) {
                reflectDir = mix(reflectDir, reflect(refIncidentDir, gData.geomNormal), pow2(linearStep(0.5, -0.3, dot(reflectDir, gData.geomNormal))));
            }
            reflectDir = normalize(reflectDir);

            // Resolve the thin interface at the fragment. Both queries keep the full distance to an occluder.
            vec3 worldPos = coords_pos_viewToWorld(startViewPos, gbufferModelViewInverse) + cameraPosition;
            ivec3 emittingCell = ivec3(floor(worldPos - _voxel_gridOriginF - coords_dir_viewToWorld(gData.geomNormal) * 0.005));
            float waterY = GI_RAY_END;
            if (!isWater && waterStartViewZ > -65536.0) {
                vec3 waterViewPos = coords_toViewCoord(screenPos, waterStartViewZ, global_camProjInverse);
                waterY = (gbufferModelViewInverse * vec4(waterViewPos, 1.0)).y + cameraPosition.y;
            }
            vec3 refractColor = vec3(0.0);
            if (!totalInternalReflection) {
                refractColor = translucent_trace(startViewPos, refractDir, gData.lmCoord.y, underwater != isWater, waterY, emittingCell, gData.materialID);
            }
            float MDotV = saturate(abs(dot(microNormal, viewDir)));
            // Not physically correct, but normal mapping can mess up fresnel, causing random blackout at edges.
            MDotV = max(MDotV, abs(dot(gData.geomNormal, viewDir)) * 0.5);

            // Exit refraction Fresnel - only for non-water translucents viewed from air (double-refract path)
            if (!isWater && !totalInternalReflection) {
                float exitCosThetaI = saturate(abs(dot(offsetDir, gData.geomNormal)));
                float exitFresnelTransmittance = fresnel_dielectricDielectric_transmittance(exitCosThetaI, material.hardCodedIOR, underwater ? 1.3333 : AIR_IOR);
                refractColor *= exitFresnelTransmittance;
            }

            transient_translucentRefraction_store(texelPos, vec4(refractColor, totalInternalReflection ? -1.0 : MDotV));

            vec3 reflectColor = translucent_trace(startViewPos, reflectDir, gData.lmCoord.y, underwater, waterY, emittingCell, gData.materialID);

            float NDotL = dot(gData.normal, reflectDir);
            transient_translucentReflection_store(texelPos, vec4(reflectColor, NDotL));
        }
    }
}
