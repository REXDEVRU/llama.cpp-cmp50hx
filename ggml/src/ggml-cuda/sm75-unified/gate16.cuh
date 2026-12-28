#pragma once
#include "../mmq.cuh"
#include "../quantize.cuh"

// Use exactly the paired Q8_0 Group layout from FFN32. N affects only the
// activations, accumulators, output, and partial-sum scratch.
#include "layout.cuh"

namespace direct16 {
using ffn32::Group;
using ffn32::H;
using ffn32::reorder;
constexpr int N=16;
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q8_1_mmq)==144);

template<bool Fused, bool Inspect>
__global__ __launch_bounds__(128,3) void gate16(
    const Group *__restrict__ weights, const int4 *__restrict__ y,
    float *__restrict__ dst, float *__restrict__ tmp, float *raw_up, float *raw_gate) {
#if __CUDA_ARCH__ == 750
    constexpr int M=Fused?6912:6144;
    constexpr int steps=H/256;
    static_assert(ggml_cuda_mmq_get_I(GGML_TYPE_Q8_0,N,false,GGML_PREC_Q8)==128);
    static_assert(ggml_cuda_mmq_get_K_vram(GGML_TYPE_Q8_0,N,false,GGML_PREC_Q8)==256);
    __shared__ int4 act[2*N*9];
    const int lane=threadIdx.x, warp=threadIdx.y, t=warp*32+lane;
    // CUDA1 splits each original 128-row tile into two 64-row CTAs
    // without changing any of the 56 stock Stream-K boundaries.
    const int cta=blockIdx.x/2, half_row=(blockIdx.x%2)*64;
    const int first=Fused?0:cta*(M/128*steps)/56;
    const int end=Fused?steps:(cta+1)*(M/128*steps)/56;
    for (int begin=first;begin<end;) {
        const int it=begin/steps;
        const int stop=min(end,(it+1)*steps);
        const int base=Fused?blockIdx.x*32:it*128+half_row;
        const Group *row=weights+(base/(Fused?8:16)+warp)*steps;
        float sum[N/8][4]={};
        for(int step=begin; step<stop; ++step) {
            const int k=step%steps;
            const int4 *input=y+k*(2*N*9);
            int4 regs[8];
            half2 scales[8];
#pragma unroll
            for(int b=0;b<8;++b) {
                regs[b]=row[k].q[b][lane];
                scales[b]=row[k].d[b][lane/4];
            }
#pragma unroll
            for(int i=0;i<2*N*9;i+=128) {
                if(i+t<2*N*9) act[i+t]=input[i+t];
            }
            __syncthreads();
#pragma unroll
            for(int b=0;b<8;++b) {
                tile<16,8,int> A;
                const int4 a=regs[b];
                A.x[0]=a.x; A.x[1]=a.y; A.x[2]=a.z; A.x[3]=a.w;
                const float da[2]={__half2float(scales[b].x),__half2float(scales[b].y)};
                const int *yb=(const int *)act+(b/4)*N*36;
#pragma unroll
                for(int j=0;j<N/8;++j) {
                    tile<8,8,int> B;
                    tile<16,8,int> C;
                    const int *q=yb+(8*j+lane/4)*36+4+(b%4)*8+lane%4;
                    B.x[0]=q[0]; B.x[1]=q[4];
                    ggml_cuda_mma::mma(C,A,B);
#pragma unroll
                    for(int l=0;l<4;++l) {
                        const int col=8*j+2*(lane%4)+l%2;
                        sum[j][l]+=C.x[l]*da[l/2]*__int_as_float(yb[col*36+b%4]);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for(int j=0;j<N/8;++j) {
#pragma unroll
            for(int l=0;l<(Fused?2:4);++l) {
                const int col=8*j+2*(lane%4)+l%2;
                const int i=warp*(Fused?8:16)+lane/4+8*(l/2);
                const int pos=col*M+base+i;
                if constexpr(Fused) {
                    if constexpr(Inspect) {raw_up[pos]=sum[j][l]; raw_gate[pos]=sum[j][l+2];}
                    dst[pos]=ggml_cuda_op_glu_single(GGML_GLU_OP_SWIGLU,sum[j][l+2],sum[j][l],0);
                } else if(stop%steps!=0) {
                    tmp[(cta*N+col)*128+half_row+i]=sum[j][l];
                } else {
                    dst[pos]=sum[j][l];
                }
            }
        }
        begin=stop;
    }
#else
    NO_DEVICE_CODE;
#endif
}

template<bool Fused,bool Inspect=false>
void launch(cudaStream_t s,const Group *w,const int *y,void *dst,float *tmp,
            float *up=nullptr,float *gate=nullptr) {
    gate16<Fused,Inspect><<<Fused?216:112,dim3(32,4),0,s>>>(
        w,(const int4 *)y,(float *)dst,tmp,up,gate);
    if constexpr(!Fused) {
        constexpr int M=6144;
        const auto one=init_fastdiv_values(1);
        const auto cfg=ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0,N,false,GGML_CUDA_CC_TURING,GGML_PREC_Q8);
        mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0,N,false,GGML_PREC_Q8,GGML_TYPE_F32>
            <<<dim3(56,4),dim3(32,cfg.nthreads/64),0,s>>>(nullptr,nullptr,(float *)dst,tmp,
            init_fastdiv_values(H/32),M,N,M,one,M*N,one,M*N,one,make_uint3(0,0,0));
    }
}
}
