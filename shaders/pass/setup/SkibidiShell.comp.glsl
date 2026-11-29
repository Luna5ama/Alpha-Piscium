#include "/util/Colors.glsl"
#include "/techniques/displaytransform/TargetGamut.glsl"
#include "/techniques/displaytransform/SkibidiJz.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
const ivec3 workGroups = ivec3(65, 33, 1);
layout(r32f) writeonly uniform image2D uimg_skibidiShell;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThan(p, ivec2(512, 256))))
        return;
    float h = 6.28318530718 * float(p.x % 512) / 512.;
    vec2 direction = vec2(cos(h), sin(h));
    float t = float(p.y) / 256.;
    float lo = 0., hi = .6;
    if (p.y > 0 && p.y < 256) {
        for (int i = 0; i < 20; ++i) {
            float mid = (lo + hi) * .5;
            vec3 rgb = skTargetRGB(t, direction * mid);
            if (all(greaterThanEqual(rgb, vec3(0.))) && all(lessThanEqual(rgb, vec3(1.))))
                lo = mid;
            else
                hi = mid;
        }
    }
    imageStore(uimg_skibidiShell, p, vec4(lo));
}
