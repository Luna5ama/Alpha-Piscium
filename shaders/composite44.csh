#version 460 compatibility
#define COMP 1
#define BLOOM_PASS 8
#define BLOOM_FIRST_UPSAMPLE
/*const*/
#define BLOOM_RENDER_SCALE 0.0078125
/*const*/

#include "/techniques/Bloom.comp.glsl"
