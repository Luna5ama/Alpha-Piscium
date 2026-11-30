#include "/Base.glsl"
#include "/techniques/textile/CSR32F.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(AP_RENDER_DISPATCH_SCALE, AP_RENDER_DISPATCH_SCALE);

/*const*/
#define CLEAR_IMAGE1 uimg_csr32f
#define CLEAR_IMAGE2 CLEAR_IMAGE1
#define CLEAR_IMAGE3 CLEAR_IMAGE1
#define CLEAR_IMAGE4 CLEAR_IMAGE1

layout(r32f) uniform writeonly image2D CLEAR_IMAGE1;

#define CLEAR_IMAGE_SIZE ivec2(uval_renderImageSizeI)

#define CLEAR_OFFSET1 _CSR32F_TILE1_OFFSET
#define CLEAR_COLOR1 vec4(65536.0)
#define CLEAR_OFFSET2 _CSR32F_TILE2_OFFSET
#define CLEAR_COLOR2 vec4(0.0)
#define CLEAR_OFFSET3 _CSR32F_TILE3_OFFSET
#define CLEAR_COLOR3 vec4(65536.0)
#define CLEAR_OFFSET4 _CSR32F_TILE4_OFFSET
#define CLEAR_COLOR4 vec4(0.0)
/*const*/

#include "/techniques/Clear.comp.glsl"
