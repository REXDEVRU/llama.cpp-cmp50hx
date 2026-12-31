#pragma once
#include "../mmq.cuh"

namespace muse_mmq {
// Each logical MMQ block owns a consecutive range of (tile, K chunk).
// Cooperating CTAs own disjoint rows within the same tile and scratch.
template<bool Paired> struct partition {
    static constexpr int rows = Paired ? 32 : 64;
    static constexpr int parts = 128 / rows;
    int block, row, first, end;

    __device__ __forceinline__ explicit partition(int work) {
        block = blockIdx.x / parts;
        row = (blockIdx.x % parts) * rows;
        const int count = gridDim.x / parts;
        first = block * work / count;
        end = (block + 1) * work / count;
    }
};

template<int M, int N>
inline void finish(cudaStream_t s, int blocks, float * dst, float * tmp) {
    if ((M/128) % blocks == 0) {
        return;
    }
    const auto one = init_fastdiv_values(1);
    const auto cfg = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0,N,false,GGML_CUDA_CC_TURING,GGML_PREC_Q8);
    mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0,N,false,GGML_PREC_Q8,GGML_TYPE_F32>
        <<<dim3(blocks,4),dim3(32,cfg.nthreads/64),0,s>>>(nullptr,nullptr,dst,tmp,
        init_fastdiv_values(ffn32::H/32),M,N,M,one,M*N,one,M*N,one,make_uint3(0,0,0));
}
}
