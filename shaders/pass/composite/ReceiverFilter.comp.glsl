#include "/util/FullScreenComp.glsl"
#include "/util/Coords.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);
uniform sampler2D usam_receiverRaw;
#if RECEIVER_STAGE == 4
layout(rgba16f) uniform writeonly image2D uimg_receiverFiltered;
#endif

// Two reductions (half, quarter) and one reconstructed half image occupy disjoint
// rectangles. A coarse guide stores its representative full-resolution pixel.
#if SETTING_RECEIVER_FILTER == 2
layout(rgba16f) uniform image2D uimg_receiverPyramid;
layout(r32ui) uniform uimage2D uimg_receiverGuide;
#endif

ivec2 levelSize(int level) {
    return (uval_renderImageSizeI + (1 << level) - 1) >> level;
}
#if SETTING_RECEIVER_FILTER == 2
int area(ivec2 size) { return size.x * size.y; }
bool pyramidFits() {
    return area(levelSize(1)) * 2 + area(levelSize(2)) <= area(imageSize(uimg_receiverPyramid));
}
ivec2 tilePixel(ivec2 p, int level, bool reconstructed) {
    int offset = level == 2 ? area(levelSize(1)) : (reconstructed ? area(levelSize(1)) + area(levelSize(2)) : 0);
    int index = offset + p.y * levelSize(level).x + p.x;
    int width = imageSize(uimg_receiverPyramid).x;
    return ivec2(index % width, index / width);
}
#endif

struct Sample {
    ivec2 pixel;
    vec4 signal;
    float z;
    vec3 normal;
    uint material;
};
Sample readSample(ivec2 p, int level, bool reconstructed) {
    Sample s;
    s.pixel = p;
    #if SETTING_RECEIVER_FILTER == 2
    if (level > 0) {
        uint i = imageLoad(uimg_receiverGuide, tilePixel(p, level, false)).r;
        uint width = uint(uval_renderImageSizeI.x);
        s.pixel = ivec2(i % width, i / width);
        s.signal = imageLoad(uimg_receiverPyramid, tilePixel(p, level, reconstructed));
    } else
    #endif
    {
        s.signal = texelFetch(usam_receiverRaw, p, 0);
    }
    s.z = texelFetch(usam_gbufferSolidViewZ, s.pixel, 0).r;
    uvec4 g = texelFetch(usam_gbufferSolidData1, s.pixel, 0);
    s.normal = coords_octDecode11(unpackSnorm4x8(g.r).xy);
    s.material = g.a >> 16u;
    return s;
}

void accumulate(Sample center, Sample tap, vec2 spatial, inout vec4 sum, inout vec2 norm) {
    float depthScale = max(0.04, abs(center.z) * 0.0015);
    float dz = (tap.z - center.z) / depthScale;
    vec2 w = spatial * exp2(-dz * dz) * smoothstep(0.75, 0.97, dot(center.normal, tap.normal));
    // Channel validity is independent, including an eligible but completely dark SSS sample.
    if (center.signal.x >= 0.0 && tap.signal.x >= 0.0 && center.material == tap.material) {
        sum.rgb += w.x * tap.signal.rgb;
        norm.x += w.x;
    }
    if (center.signal.a >= 0.0 && tap.signal.a >= 0.0) {
        sum.a += w.y * tap.signal.a;
        norm.y += w.y;
    }
}
vec4 resolveWeights(Sample center, vec4 sum, vec2 norm) {
    return vec4(norm.x > 0.0 ? sum.rgb / norm.x : center.signal.rgb,
                norm.y > 0.0 ? sum.a / norm.y : center.signal.a);
}

#if RECEIVER_STAGE <= 2 && SETTING_RECEIVER_FILTER == 2
void reduceLevel(ivec2 p, int child) {
    Sample samples[4];
    float meanZ = 0.0;
    vec3 meanN = vec3(0.0);
    // Sky is a separate domain. Choose among geometry when the quad contains a silhouette.
    float count = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 q = min(p * 2 + ivec2(i & 1, i >> 1), levelSize(child) - 1);
        samples[i] = readSample(q, child, false);
        if (samples[i].z > -65536.0) {
            meanZ += samples[i].z;
            meanN += samples[i].normal;
            count += 1.0;
        }
    }
    meanZ /= max(count, 1.0);
    meanN /= max(count, 1.0);
    int major = 0;
    float best = 1e30;
    for (int i = 0; i < 4; ++i) {
        float cost = abs(samples[i].z - meanZ) / max(abs(meanZ) * 0.0015, 0.04) + 1.0 - dot(meanN, samples[i].normal);
        if (samples[i].z > -65536.0 && cost < best) {
            major = i;
            best = cost;
        }
    }
    Sample center = samples[major];
    vec4 sum = vec4(0.0);
    vec2 norm = vec2(0.0);
    for (int i = 0; i < 4; ++i) accumulate(center, samples[i], vec2(1.0), sum, norm);
    ivec2 dst = tilePixel(p, child + 1, false);
    imageStore(uimg_receiverPyramid, dst, resolveWeights(center, sum, norm));
    imageStore(uimg_receiverGuide, dst, uvec4(uint(center.pixel.y * uval_renderImageSizeI.x + center.pixel.x)));
}
#endif

#if RECEIVER_STAGE >= 3
vec4 reconstruct(ivec2 p, int level) {
    Sample center = readSample(p, level, false);
    if (center.signal.x < 0.0 && center.signal.a < 0.0) return center.signal;
    vec4 fine = vec4(0.0), coarse = vec4(0.0);
    vec2 wf = vec2(0.0), wc = vec2(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 offset = ivec2(x, y);
            ivec2 q = clamp(p + offset, ivec2(0), levelSize(level) - 1);
            float spatial = float((2 - abs(x)) * (2 - abs(y)));
            accumulate(center, readSample(q, level, false), vec2(spatial), fine, wf);
        }
    }
    vec4 filtered = resolveWeights(center, fine, wf);
    #if SETTING_RECEIVER_FILTER == 2
    if (pyramidFits()) {
        #if RECEIVER_STAGE == 3
        // Widen the quarter-resolution photon support before reconstructing the full image.
        const int coarseExtent = 2;
        #else
        const int coarseExtent = 1;
        #endif
        ivec2 coarseCenter = p >> 1;
        vec2 coarsePhase = vec2(coarseCenter) - ((vec2(p) + 0.5) * 0.5 - 0.5);
        for (int y = -coarseExtent; y <= coarseExtent; ++y) {
            for (int x = -coarseExtent; x <= coarseExtent; ++x) {
                bool withinSSSKernel = max(abs(x), abs(y)) <= 1;
                if (!withinSSSKernel && center.signal.a < 0.0) continue;
                ivec2 offset = ivec2(x, y);
                ivec2 tap = clamp(coarseCenter + offset, ivec2(0), levelSize(level + 1) - 1);
                vec2 delta = vec2(offset) + coarsePhase;
                float distance2 = dot(delta, delta);
                // Leaf scattering retains the original support and kernel.
                float sssWeight = withinSSSKernel ? exp2(-distance2) : 0.0;
                vec2 spatial = vec2(sssWeight, exp2(-0.45 * distance2));
                accumulate(center, readSample(tap, level + 1, level == 0), spatial, coarse, wc);
            }
        }
    }
    vec4 wide = resolveWeights(center, coarse, wc);
    float radius = 48.0 / max(abs(center.z), 0.1);
    vec2 blend = vec2(0.5, 0.75 * smoothstep(1.0, 6.0, radius)) * step(vec2(0.0001), wc);
    filtered = mix(filtered, wide, blend.xxxy);
    #else
    float radius = 32.0 / max(abs(center.z), 0.1);
    #endif
    filtered.a = mix(center.signal.a, filtered.a, saturate(radius));
    return filtered;
}
#endif
void main() {
    ivec2 p = texelPos;
    #if SETTING_RECEIVER_FILTER == 2 && RECEIVER_STAGE <= 2
    if (pyramidFits() && all(lessThan(p, levelSize(RECEIVER_STAGE)))) reduceLevel(p, RECEIVER_STAGE - 1);
    #elif SETTING_RECEIVER_FILTER == 2 && RECEIVER_STAGE == 3
    if (pyramidFits() && all(lessThan(p, levelSize(1)))) imageStore(uimg_receiverPyramid, tilePixel(p, 1, true), reconstruct(p, 1));
    #elif RECEIVER_STAGE == 4
    if (all(lessThan(p, uval_renderImageSizeI))) imageStore(uimg_receiverFiltered, p, reconstruct(p, 0));
    #endif
}
