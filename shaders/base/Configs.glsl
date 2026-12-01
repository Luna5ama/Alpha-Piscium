const float ambientOcclusionLevel = 0.0;
const float shadowDistanceRenderMul = 1.0;
const float shadowIntervalSize = 0.0;
#ifdef SETTING_DEBUG_RTWSM
const bool generateShadowMipmap = true;
#endif
const bool shadowHardwareFiltering = true;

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
const int colortex13Format = R32F; // GBuffer Translucent ViewZ
const int colortex14Format = RGB10_A2; // Translucent Color

const int colortex19Format = RGBA32UI;
const int colortex20Format = R32UI;
const int colortex21Format = R32F;
const int colortex22Format = RGBA32UI;
const int colortex23Format = R32UI;
const int colortex24Format = RGBA16F;
const int colortex25Format = R32F;
const int colortex26Format = RGBA8; // First-person enchantment glint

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

const bool colortex8Clear = false;
const bool colortex9Clear = false;
const bool colortex10Clear = false;

const bool colortex11Clear = false;
const bool colortex12Clear = false;
const bool colortex13Clear = false;

const bool colortex14Clear = true;
const vec4 colortex14ClearColor = vec4(1.0, 1.0, 1.0, 0.0);

const bool colortex19Clear = true;
const vec4 colortex19ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex20Clear = true;
const vec4 colortex20ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex21Clear = true;
const vec4 colortex21ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex22Clear = true;
const vec4 colortex22ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex23Clear = true;
const vec4 colortex23ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex24Clear = true;
const vec4 colortex24ClearColor = vec4(1.0, 1.0, 1.0, 1.0);
const bool colortex26Clear = true;
const vec4 colortex26ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const bool colortex25Clear = true;
const vec4 colortex25ClearColor = vec4(0.0, 0.0, 0.0, 0.0);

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