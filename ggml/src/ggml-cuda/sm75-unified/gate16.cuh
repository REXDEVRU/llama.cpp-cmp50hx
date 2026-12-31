#pragma once
#include "../mmq.cuh"
#include "../quantize.cuh"

// Use exactly the paired Q8_0 Group layout from FFN32. N affects only the
// activations, accumulators, output, and partial-sum scratch.
#include "layout.cuh"
#include "stream-k.cuh"

namespace direct16 {
using ffn32::Group;
using ffn32::H;
using ffn32::reorder;
constexpr int N=16;
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q8_1_mmq)==144);

template<bool Fused, bool Split, bool Inspect>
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
    const muse_mmq::partition<Fused> part(M/128*steps);
    const int first=Split ? part.first : 0;
    const int end=Split ? part.end : steps;
    for (int begin=first;begin<end;) {
        const int it=begin/steps;
        const int stop=min(end,(it+1)*steps);
        const int base=Split ? it*128+part.row : blockIdx.x*(Fused?32:64);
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
        const bool partial=Split && stop%steps!=0;
#pragma unroll
        for(int j=0;j<N/8;++j) {
#pragma unroll
            for(int l=0;l<(Fused?2:4);++l) {
                const int col=8*j+2*(lane%4)+l%2;
                const int row=warp*(Fused?8:16)+lane/4+8*(l/2);
                const int pos=col*M+base+row;
                const int scratch=(part.block*N+col)*128+part.row+row;
                if constexpr (Fused && Split) {
                    if (partial) {
                        tmp[scratch]=sum[j][l];
                        tmp[(gridDim.x/4)*N*128+scratch]=sum[j][l+2];
                    } else {
                        raw_up[pos]=sum[j][l];
                        raw_gate[pos]=sum[j][l+2];
                    }
                } else if constexpr (Fused) {
                    if constexpr(Inspect) {raw_up[pos]=sum[j][l]; raw_gate[pos]=sum[j][l+2];}
                    dst[pos]=ggml_cuda_op_glu_single(GGML_GLU_OP_SWIGLU,sum[j][l+2],sum[j][l],0);
                } else if(partial) {
                    tmp[scratch]=sum[j][l];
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
void launch(cudaStream_t s,const Group *w,const int *y,void *dst,float *tmp,int blocks,
            float *up=nullptr,float *gate=nullptr) {
    constexpr int M=Fused?6912:6144;
    if (tmp) {
        gate16<Fused,true,Inspect><<<blocks*muse_mmq::partition<Fused>::parts,dim3(32,4),0,s>>>(
            w,(const int4 *)y,(float *)dst,tmp,up,gate);
    } else {
        gate16<Fused,false,Inspect><<<M/(Fused?32:64),dim3(32,4),0,s>>>(
            w,(const int4 *)y,(float *)dst,nullptr,up,gate);
        return;
    }
    if constexpr (Fused) {
        muse_mmq::finish<M,N>(s,blocks,up,tmp);
        muse_mmq::finish<M,N>(s,blocks,gate,tmp+blocks*N*128);
    } else {
        muse_mmq::finish<M,N>(s,blocks,(float *)dst,tmp);
    }
}
}
