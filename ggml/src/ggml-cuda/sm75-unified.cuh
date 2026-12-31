#pragma once
#include "common-context.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
extern char muse_gate_tag, muse_up_tag;
inline bool muse_packed(const ggml_tensor * t) {
    return t && (t->extra == &muse_gate_tag || t->extra == &muse_up_tag);
}
bool muse_pack_pair(ggml_tensor * gate, ggml_tensor * up, int device, bool commit);
void muse_slice(ggml_backend_cuda_context & ctx, ggml_tensor * gate, ggml_tensor * up,
                const ggml_tensor & x, ggml_tensor & out, int full, int first);
void muse_pair(ggml_backend_cuda_context & ctx, ggml_tensor * gate, ggml_tensor * up,
               ggml_tensor * glu, bool fuse_mmq, bool mmvq);
void muse_read(cudaStream_t stream, const ggml_tensor * t, void * dst, size_t offset,
               size_t size, size_t count, size_t pitch, size_t dst_pitch);
void muse_single(ggml_backend_cuda_context & ctx, ggml_tensor * node);
#else
inline bool muse_packed(const ggml_tensor *) { return false; }
#endif
