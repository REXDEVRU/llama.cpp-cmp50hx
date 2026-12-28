#pragma once
#include "../mmvq.cuh"
#include "../common-reduce.cuh"
#include "../quantize.cuh"
#include "../vecdotq.cuh"
#include "../unary.cuh"

#include "layout.cuh"

namespace direct1 {
using ffn32::Group;
using ffn32::H;
using ffn32::reorder;
constexpr int N=1;
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q8_1)==36);
static_assert(H/32==208 && VDR_Q8_0_Q8_1_MMVQ==2);

// Each int4 stores words p and p+4 of two rows. Exchange with the
// adjacent lane to recover the two consecutive DP4A inputs of MMVQ.
template<bool Middle,bool Inspect>
__global__ __launch_bounds__(256,2) void gate1(
        const Group *__restrict__ packed,const block_q8_1 *__restrict__ y,
        float *__restrict__ glu,float *__restrict__ up,float *__restrict__ gate) {
#if __CUDA_ARCH__ == 750
    constexpr int groups=Middle?6144/16:6912/8;
    const int lane=threadIdx.x, b=threadIdx.y, row=lane/4;
    const int p=lane%4;
    const bool odd=p&1;
    const int part=(p>>1)+2*(p&1);
    const Group *w=packed+(blockIdx.x+blockIdx.y*groups)*26;
    // Stock thread 32*s + 4*b + part visits 8*s+b, then every 32nd block.
    float2 sum[4]={};
#pragma unroll 4
    for(int k=0;k<26;++k) {
        const int4 a=w[k].q[b][lane];
        const half2 scale=w[k].d[b][row];
        const int x=__shfl_xor_sync(0xffffffff,odd?a.x:a.z,1);
        const int z=__shfl_xor_sync(0xffffffff,odd?a.y:a.w,1);
        const int v0[2]={odd?x:a.x,odd?a.z:x};
        const int v1[2]={odd?z:a.y,odd?a.w:z};
        const block_q8_1 &in=y[8*k+b];
        const int u[2]={get_int_b4(in.qs,2*part),get_int_b4(in.qs,2*part+1)};
        const float dy=__half2float(__low2half(in.ds));
        sum[k%4].x+=vec_dot_q8_0_q8_1_impl<float,2>(v0,u,__half2float(scale.x),dy);
        sum[k%4].y+=vec_dot_q8_0_q8_1_impl<float,2>(v1,u,__half2float(scale.y),dy);
    }
    // Preserve the stock order across warps before its 32-lane reduction.
#pragma unroll
    for(int s=1;s<4;++s) {
        sum[0].x+=sum[s].x;
        sum[0].y+=sum[s].y;
    }
    __shared__ float2 partial[8][33];
    partial[row][4*b+part]=sum[0];
    __syncthreads();
    const float2 pair=partial[b][lane];
    const float lo=warp_reduce_sum<32,true>(pair.x);
    const float hi=warp_reduce_sum<32,true>(pair.y);
    if(lane==0) {
        const int i=blockIdx.x*(Middle?16:8)+b;
        if constexpr(Middle) {
            float *out=blockIdx.y?up:gate;
            out[i]=lo; out[i+8]=hi;
        } else {
            if constexpr(Inspect) { up[i]=lo; gate[i]=hi; }
            glu[i]=ggml_cuda_op_glu_single(GGML_GLU_OP_SWIGLU,hi,lo,0);
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

template<bool Middle,bool Inspect>
void launch(cudaStream_t s,const Group *w,const block_q8_1 *y,void *glu,void *up,void *gate) {
    const dim3 grid(Middle?384:864,Middle?2:1);
    gate1<Middle,Inspect><<<grid,dim3(32,8),0,s>>>(w,y,(float *)glu,(float *)up,(float *)gate);
}
}
