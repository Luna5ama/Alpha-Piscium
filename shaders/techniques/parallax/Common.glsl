#ifndef INCLUDE_techniques_parallax_Common_glsl
#define INCLUDE_techniques_parallax_Common_glsl a

ivec2 parallax_mipPackedSize(ivec2 baseSize, int level) {
    return ((baseSize - 1) >> level) + 1;
}

ivec2 parallax_mipPackedOffset(ivec2 baseSize, int level) {
    // Level zero lives in blocks_n. Packing from level one fits a 16K atlas
    // in the existing 8192 x 12288 image, including the row of smaller mips.
    if (level == 0) {
        return ivec2(-1);
    }
    if (level == 1) {
        return ivec2(0);
    }

    ivec2 offset = ivec2(0, parallax_mipPackedSize(baseSize, 1).y);
    for (int i = 2; i < level; i++) {
        offset.x += parallax_mipPackedSize(baseSize, i).x;
    }
    return offset;
}

#endif
