#pragma once

#include "common-context.cuh"

// Called only for consecutive dense Q8_0 projections validated by fusion.cu.
void ggml_cuda_muse_q8_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int count);
