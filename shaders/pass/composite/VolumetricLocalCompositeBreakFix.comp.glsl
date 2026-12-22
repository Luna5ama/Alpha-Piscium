#include "/util/BitPacking.glsl"
#include "/util/Coords.glsl"
#include "/util/Rand.glsl"
#include "/techniques/TAAInput.glsl"

layout(local_size_x = 64) in;

#include "/techniques/atmospherics/air/RaymarchScreenViewAtmosphere.glsl"

layout(rgba16f) restrict uniform image2D uimg_main;

void main() {
    uint linearGroupIndex = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint linearInvocationIndex = linearGroupIndex * gl_WorkGroupSize.x + gl_LocalInvocationIndex;
    if (linearInvocationIndex < global_dispatchSize1.w) {
        uint texelPosEncoded = indirectComputeData[linearInvocationIndex];
        ivec2 texelPos = ivec2(unpackUInt2x16(texelPosEncoded));
        float viewZ = texelFetch(usam_gbufferSolidViewZ, texelPos, 0).r;
        float noiseV = rand_stbnVec1(texelPos, frameCounter + 1);

        AtmosphereParameters atmosphere = getAtmosphereParameters();
        ScatteringResult sctrResult = raymarchScreenViewAtmosphere(
            texelPos,
            0.0,
            viewZ, 
            SETTING_LIGHT_SHAFT_DEPTH_BREAK_CORRECTION_SAMPLES, 
            noiseV
        );

        vec4 outputColor = texelFetch(usam_main, texelPos, 0);
        outputColor.rgb *= sctrResult.transmittance;
        outputColor.rgb += sctrResult.inScattering;
        #ifndef TAA_INPUT_SEPARATE_PASS
        outputColor.rgb = taaInput_fromLinear(outputColor.rgb);
        #endif
        imageStore(uimg_main, texelPos, outputColor);
    }
}
