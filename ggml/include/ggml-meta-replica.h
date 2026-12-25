#pragma once

#include "ggml-backend.h"

// Borrow a full static replica for reading. The producer owns its lifetime.
// Callers must order reads after production and before reuse or reallocation.
extern "C" {
GGML_API ggml_tensor * ggml_backend_meta_read_replica(ggml_tensor * tensor, ggml_backend_dev_t device);
}
