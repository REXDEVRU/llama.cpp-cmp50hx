#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_df7_topk(ggml_backend_cuda_context & ctx, const ggml_tensor * src, int k, int offset, void * host);

bool ggml_cuda_df7_walk(ggml_backend_cuda_context & ctx, const ggml_tensor * src, int32_t * host);
