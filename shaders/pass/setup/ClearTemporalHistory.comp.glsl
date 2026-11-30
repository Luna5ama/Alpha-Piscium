#include "/Base.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(1.0, 1.0);

layout(rgba16f) uniform writeonly image2D uimg_rgba16f;
layout(rg32ui) uniform writeonly uimage2D uimg_rg32ui;

layout(r32ui) uniform writeonly uimage2D uimg_r32ui;

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pixel, uval_mainImageSizeI))) return;
    history_temporalRadianceEven_store(pixel, uvec4(0u));
    history_temporalRadianceOdd_store(pixel, uvec4(0u));
    history_temporalAppearance_store(pixel, vec4(0.0));
    history_temporalColorEven_store(pixel, vec4(0.0));
    history_temporalColorOdd_store(pixel, vec4(0.0));
    history_temporalEdgeEven_store(pixel, vec4(0.0));
    history_temporalEdgeOdd_store(pixel, vec4(0.0));
    history_temporalStateEven_store(pixel, uvec4(0u));
    history_temporalStateOdd_store(pixel, uvec4(0u));
}
