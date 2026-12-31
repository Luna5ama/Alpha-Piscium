const float ambientOcclusionLevel = 0.0;
const float shadowDistanceRenderMul = 1.0;
const float shadowIntervalSize = 0.0;
const bool generateShadowMipmap = true;
const bool shadowHardwareFiltering = true;
const bool shadowtexMipmap = true;
const bool shadowtex0Mipmap = true;
const bool shadowtex1Mipmap = true;

/*
const int colortex0Format = RGBA16F; // Main 1
const int colortex1Format = RGBA16F; // Temp1
const int colortex2Format = RGBA16F; // Temp2
const int colortex3Format = RGBA16F; // Temp3
const int colortex4Format = RGBA8; // Temp4
const int colortex5Format = RGBA8; // Temp5
const int colortex6Format = RGBA8; // Temp6
const int colortex8Format = RGBA32UI; // GBuffer Solid Data 32UI
const int colortex9Format = R32UI; // GBuffer Solid Data 8UN
const int colortex10Format = R32F; // GBuffer Solid ViewZ
const int colortex11Format = RGBA32UI; // GBuffer Translucent Data 32UI
const int colortex12Format = R32UI; // GBuffer Translucent Data 8UN
const int colortex13Format = R32F; // Terrain viewZ before parallax
const int colortex14Format = RGB10_A2; // Translucent Color

const int shadowcolor0Format = R16F; // Depth offset
const int shadowcolor2Format = RGB10_A2; // Translucent color
const int shadowcolor3Format = RG16; // Unwarped UV
const int shadowcolor4Format = R32F; // Pixel area
const int shadowcolor5Format = RGBA8; // Water mask
const int shadowcolor6Format = RGB10_A2; // Water normal
*/

const bool colortex0Clear = false;

const bool colortex1Clear = false;
const vec4 colortex1ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex2Clear = false;
const vec4 colortex2ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex3Clear = false;
const vec4 colortex3ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex4Clear = true;
const vec4 colortex4ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex5Clear = true;
const vec4 colortex5ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex6Clear = true;
const vec4 colortex6ClearColor = vec4(0.0, 0.0, 0.0, 0.0);

// Iris on 26.4 OpenGL drops compute writes to colortex (see Final.frag.glsl), and integer targets cannot
// have mips generated, so Iris clears the G-buffer there.
// Older Iris cannot clear integer targets, so ClearScreen1 does it.
#if MC_VERSION >= 260400
const bool colortex8Clear = true;
const vec4 colortex8ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex9Clear = true;
const vec4 colortex9ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex10Clear = true;
const vec4 colortex10ClearColor = vec4(-65536.0, 0.0, 0.0, 0.0);

const bool colortex11Clear = true;
const vec4 colortex11ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex12Clear = true;
const vec4 colortex12ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
#else
const bool colortex8Clear = false;
const bool colortex9Clear = false;
const bool colortex10Clear = false;

const bool colortex11Clear = false;
const bool colortex12Clear = false;
#endif
const bool colortex13Clear = false;

const bool colortex14Clear = true;
const vec4 colortex14ClearColor = vec4(1.0, 1.0, 1.0, 0.0);

const bool shadowcolor0Clear = true;
const vec4 shadowcolor0ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool shadowcolor2Clear = true;
const vec4 shadowcolor2ClearColor = vec4(1.0, 1.0, 1.0, 1.0);
const bool shadowcolor3Clear = true;
const vec4 shadowcolor3ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool shadowcolor4Clear = true;
const vec4 shadowcolor4ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool shadowcolor5Clear = true;
const vec4 shadowcolor5ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool shadowcolor6Clear = true;
const vec4 shadowcolor6ClearColor = vec4(0.0, 1.0, 0.0, 0.0);

#ifdef VOXY
/*
const int colortex16Format = RGBA32UI; // Voxy Data (UV, Color, Face, Lightmap, ID) - Replaces 16 & 17 requirement with a single large buffer or split if needed
const int colortex17Format = RGBA32UI; // Voxy Translucent Data
const int colortex18Format = RGB10_A2; // Voxy Translucent Color
*/

const bool colortex16Clear = false;
const bool colortex17Clear = false;
const bool colortex18Clear = true;
const vec4 colortex18ClearColor = vec4(1.0, 1.0, 1.0, 0.0);
#endif