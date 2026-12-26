#pragma once

#include "common-context.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// The scheduler and these kernels can be switched independently for a fixed-split comparison.
inline bool ggml_cuda_muse_rows(int64_t rows) {
    if (rows != 640) {
        return rows == 512 || rows == 768;
    }
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SM75_MUSE_640");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

inline bool ggml_cuda_muse_note_640(const char * path) {
    const char * timing = std::getenv("LLAMA_MUSE_TIMING");
    if (timing && std::strcmp(timing, "1") == 0) {
        std::fprintf(stderr, "Muse 640 dispatch %s\n", path);
    }
    return true;
}

// Called only for consecutive dense Q8_0 projections validated by fusion.cu.
void ggml_cuda_muse_q8_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int count);
