#pragma once

#include "ggml-backend.h"

struct ggml_topk_pair {
    int32_t id;
    float logit;
};

// Collect k candidates per output row from each vocabulary shard. Returns
// the number of shards written to host memory, or zero for unsupported layouts.
extern "C" {
GGML_API bool ggml_backend_meta_muse_pair(ggml_tensor * gate, ggml_tensor * up, bool commit);

GGML_API int ggml_backend_meta_topk(ggml_backend_t backend, const ggml_tensor * tensor,
                                    int k, void * host, size_t capacity);

// Borrow a full static replica for reading. The producer owns its lifetime.
// Callers must order reads after production and before reuse or reallocation.
GGML_API ggml_tensor * ggml_backend_meta_read_replica(ggml_tensor * tensor, ggml_backend_dev_t device);
}
