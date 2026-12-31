#pragma once
#include "partition.h"
#include "../unary.cuh"

namespace muse_mmq {
constexpr int area = 128*128;

// The last fragment of a projection already lives in dst. Paired FFN
// tiles keep both last fragments separate until after the two reductions.
template<bool Pair>
static __global__ void combine(slice plan, const float * sums, float * dst) {
    const int last = blockIdx.x;
    const auto f = plan.partial(last);
    if (f.slot<0 || plan.cut(last+2)-plan.cut(last+1) < plan.chunks-f.end) {
        return;
    }
    const int stride = plan.rows*128;
    const int pos = blockIdx.y*blockDim.x+threadIdx.x;
    const int index = (f.col*128 + pos/128)*stride + f.row*128 + pos%128;
    float up = 0, gate = 0;
    for (int slot=last;; --slot) {
        up += sums[slot*area+pos];
        if constexpr (Pair) gate += sums[(plan.extra()+slot)*area+pos];
        if (plan.partial(slot).begin==0) break;
    }
    if constexpr (Pair) {
        up   += sums[(2*plan.extra()+last)*area+pos];
        gate += sums[(3*plan.extra()+last)*area+pos];
        dst[index] = ggml_cuda_op_glu_single(GGML_GLU_OP_SWIGLU,gate,up,0);
    } else {
        dst[index] += up;
    }
}

template<bool Pair>
inline void finish_slice(slice plan, const float * sums, float * dst, cudaStream_t s) {
    if (plan.extra()) {
        combine<Pair><<<dim3(plan.extra(),area/256),256,0,s>>>(plan,sums,dst);
        CUDA_CHECK(cudaGetLastError());
    }
}
}
