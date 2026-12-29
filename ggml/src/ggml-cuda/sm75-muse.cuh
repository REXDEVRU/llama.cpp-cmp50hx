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

// Only target projection shapes and TP3 paths opt in. In particular the
// separate FFN experiment indexes a diagnostic array starting at 512.
inline bool ggml_cuda_muse_target_rows(int64_t rows) {
    if (rows != 256 && rows != 384) {
        return ggml_cuda_muse_rows(rows);
    }
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SM75_MUSE_SMALL");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

enum class muse_path { q8, proj, upload, norm };

template<muse_path Path>
inline void ggml_cuda_muse_note_small(int64_t rows) {
    if (rows != 256 && rows != 384) {
        return;
    }
    static const bool timing = [] {
        const char * value = std::getenv("LLAMA_MUSE_STATS");
        return value && std::strcmp(value, "1") == 0;
    }();
    static thread_local bool seen[2] = {};
    if (timing && !seen[rows == 384]) {
        constexpr const char * names[] = { "q8", "proj", "upload", "norm" };
        std::fprintf(stderr, "Muse target dispatch %s rows=%d\n", names[(int) Path], (int) rows);
        seen[rows == 384] = true;
    }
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

// Only for the TP3 Muse attention producer, after validation on all ranks.
bool ggml_cuda_muse_can_slice(const ggml_tensor * dst, int device);
void ggml_cuda_muse_proj_slice(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int first, int rows);

// The current device must match the rank. Leaves the final down projection intact.
bool ggml_cuda_muse_can_start_ffn(const ggml_cgraph * graph, int hidden);
void ggml_cuda_muse_ffn_slice(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes,
                              ggml_tensor * activation, ggml_tensor * out);
