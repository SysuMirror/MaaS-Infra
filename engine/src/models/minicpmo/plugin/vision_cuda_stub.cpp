// vision_cuda_stub.cpp - link stubs for llama-omni-specific CUDA preprocessing helpers.
// The MiniCPM-o plugin keeps vision preprocessing on the CPU (OMNI_VISION_PREPROCESS=cpu) and only
// runs the transformer on ggml-cuda, so these helpers must never be reached.
#include "omni-impl.h"
#include <cstdio>

extern "C" {
void ggml_backend_cuda_vision_upload(struct ggml_backend*, void*, const void*, size_t) { std::abort(); }
void ggml_backend_cuda_vision_copy_device(struct ggml_backend*, void*, const void*, size_t) { std::abort(); }
void ggml_backend_cuda_vision_download(struct ggml_backend*, void*, const void*, size_t) { std::abort(); }
void ggml_backend_cuda_vision_resize_pil(struct ggml_backend*, const uint8_t*, int, int, uint8_t*, uint8_t*, int, int,
                                         const int32_t*, const int32_t*, int, const int32_t*, const int32_t*, int,
                                         void*, size_t) { std::abort(); }
void ggml_backend_cuda_vision_pack_chunk(struct ggml_backend*, const uint8_t*, int, int, int, int, int, int,
                                         const float*, float*, int, int, int, int) { std::abort(); }
}
