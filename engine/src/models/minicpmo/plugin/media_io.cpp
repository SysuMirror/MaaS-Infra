// media_io.cpp - image / audio file decoding helpers for the MiniCPM-o 5.5 modality plugin.
// Mirrors llama-omni's omni.cpp helpers (stb_image decode of RGB bytes; audio bytes are decoded inside audition.cpp).
#include "vision.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#include "stb/stb_image.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace {
constexpr int     kMaxVisionImageDim = 16384;
constexpr int64_t kMaxVisionPixels   = 64LL * 1024 * 1024;
}

bool vision_image_load_from_bytes(const unsigned char * bytes, size_t bytes_length, struct vision_image_u8 * img) {
    if (!bytes || bytes_length == 0 || bytes_length > (size_t) std::numeric_limits<int>::max() || !img) {
        return false;
    }
    int nx = 0, ny = 0, nc = 0;
    if (!stbi_info_from_memory(bytes, (int) bytes_length, &nx, &ny, &nc)) {
        return false;
    }
    if (nx <= 0 || ny <= 0 || nx > kMaxVisionImageDim || ny > kMaxVisionImageDim ||
        (int64_t) nx * (int64_t) ny > kMaxVisionPixels) {
        return false;
    }
    auto * data = stbi_load_from_memory(bytes, (int) bytes_length, &nx, &ny, &nc, 3);
    if (!data) {
        return false;
    }
    if (nx <= 0 || ny <= 0 || nx > kMaxVisionImageDim || ny > kMaxVisionImageDim ||
        (int64_t) nx * (int64_t) ny > kMaxVisionPixels) {
        stbi_image_free(data);
        return false;
    }
    img->nx = nx;
    img->ny = ny;
    img->buf.resize((size_t) 3 * (size_t) nx * (size_t) ny);
    std::memcpy(img->buf.data(), data, img->buf.size());
    stbi_image_free(data);
    return true;
}
