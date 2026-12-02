vec3 receiverGlint(vec4 glint, vec3 albedo) {
    vec3 color = colors_material_toWorkSpace(glint.rgb) * glint.a;
    color = pow(color, vec3(SETTING_EMISSIVE_ARMOR_GLINT_CURVE));
    return color * exp2(SETTING_EMISSIVE_STRENGTH + SETTING_EMISSIVE_ARMOR_GLINT_MULT) * (1.0 + 4.0 * albedo);
}

LightingResult receiverLight(ivec2 texelPos, Material material, vec3 viewPos, vec3 N, vec4 shadow) {

    AtmosphereParameters atmosphere = getAtmosphereParameters();

    material.albedo = max(material.albedo, 0.0001);

    vec3 feetPlayerPos = (gbufferModelViewInverse * vec4(viewPos, 1.0)).xyz;
    vec3 worldPos = feetPlayerPos + cameraPosition;
    vec3 atmPos = atmosphere_viewToAtm(atmosphere, viewPos);
    atmPos.y = max(atmPos.y, atmosphere.bottom + 0.1);
    float viewAltitude = length(atmPos);
    vec3 upVector = atmPos / viewAltitude;
    const vec3 earthCenter = vec3(0.0, 0.0, 0.0);
    vec3 V = normalize(-viewPos);


    const float decay = 256.0 / pow2(shadow.w);
    material.sss -= rand_stbnVec1(texelPos, frameCounter) * (1.0 - rcp(1.0 + pow2(viewPos.z / decay)));

    float shadowIsSun = float(all(equal(sunPosition, shadowLightPosition)));

    float cosSunZenith = dot(uval_sunDirWorld, vec3(0.0, 1.0, 0.0));
    vec3 tSun = atmospherics_air_lut_sampleTransmittance(atmosphere, cosSunZenith, viewAltitude);
    tSun *= float(raySphereIntersectNearest(atmPos, uval_sunDirWorld, earthCenter + PLANET_RADIUS_OFFSET * upVector, atmosphere.bottom) < 0.0);
    vec4 sunShadow = mix(vec4(1.0), shadow, shadowIsSun);
    vec3 sunIrradiance = SUN_ILLUMINANCE * tSun;
    LightingResult sunLighting = directLighting(lighting_gData, material, sunIrradiance, sunShadow, V, uval_sunDirView, N);

    float cosMoonZenith = dot(uval_moonDirWorld, vec3(0.0, 1.0, 0.0));
    vec3 tMoon = atmospherics_air_lut_sampleTransmittance(atmosphere, cosMoonZenith, viewAltitude);
    tMoon *= float(raySphereIntersectNearest(atmPos, uval_moonDirWorld, earthCenter + PLANET_RADIUS_OFFSET * upVector, atmosphere.bottom) < 0.0);
    vec4 moonShadow = mix(shadow, vec4(1.0), shadowIsSun);
    vec3 moonIrradiance = MOON_ILLUMINANCE * tMoon;
    LightingResult moonLighting = directLighting(lighting_gData, material, moonIrradiance, moonShadow, V, uval_moonDirView, N);

    return lightingResult_add(sunLighting, moonLighting);
}

void doLighting(ivec2 texelPos, Material material, vec3 viewPos, vec3 N, vec4 shadow, inout vec3 mainOut, inout vec4 giOut1, inout vec4 giOut2) {
    #ifdef WORLD_FILTER_LIGHT
    vec4 filtered = texelFetch(usam_receiverFiltered, texelPos, 0);
    shadow.rgb = receiverApplyCaustic(shadow.rgb, texelPos, filtered.a);
    #endif
    LightingResult combinedLighting = receiverLight(texelPos, material, viewPos, N, shadow);
    #ifdef WORLD_FILTER_LIGHT
    combinedLighting.sss = max(filtered.rgb, vec3(0.0));
    #endif
    material.albedo = max(material.albedo, 0.0001);
    vec3 emissiveV = material.emissive;

    mainOut += 0.00001 * material.albedo;
    mainOut += emissiveV;
    mainOut += combinedLighting.diffuse;
    mainOut += combinedLighting.specular;
    mainOut += combinedLighting.sss;

    giOut1.rgb += combinedLighting.diffuseLambertian;

    giOut2.rgb += emissiveV;
}
