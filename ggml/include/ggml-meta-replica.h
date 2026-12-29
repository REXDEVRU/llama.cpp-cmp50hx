#pragma once

#include "ggml-backend.h"

struct ggml_topk_pair {
    int32_t id;
    float logit;
};

// Collect k candidates per output row from each vocabulary shard. Returns
// the number of shards written to host memory, or zero for unsupported layouts.
extern "C" {
GGML_API int ggml_backend_meta_topk(ggml_backend_t backend, const ggml_tensor * tensor,
                                    int k, void * host, size_t capacity);

// A private copy of a TP3 F32 output for a bounded grammar retry.
// Synchronize the producer after save and before reading, recycling or freeing.
struct ggml_meta_rows;
GGML_API ggml_meta_rows * ggml_meta_rows_new();
GGML_API void ggml_meta_rows_free(ggml_meta_rows * rows);
GGML_API bool ggml_meta_rows_save_async(ggml_meta_rows * rows, ggml_backend_t backend, const ggml_tensor * src);
GGML_API bool ggml_meta_rows_get(const ggml_meta_rows * rows, int row, float * dst, size_t width);

GGML_API bool ggml_meta_rows_restore(const ggml_meta_rows * rows, float * dst, size_t width);

// TP3, 16 rows. On success, wait before reading the snapshot or candidates.
// The returned host storage belongs to rows until the next save, launch or free.
// Zero means no work was queued. A second launch while pending is rejected.
GGML_API int ggml_meta_rows_topk_async(ggml_meta_rows * rows, ggml_backend_t backend, const ggml_tensor * src, int k);
GGML_API const void * ggml_meta_rows_wait(ggml_meta_rows * rows);

// Borrow a full static replica for reading. The producer owns its lifetime.
// Callers must order reads after production and before reuse or reallocation.
GGML_API ggml_tensor * ggml_backend_meta_read_replica(ggml_tensor * tensor, ggml_backend_dev_t device);
}
