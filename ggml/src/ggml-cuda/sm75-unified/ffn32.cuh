#pragma once
#include "../mmq.cuh"
#include "../quantize.cuh"

// Original staged Q8_0 path and optional gate/up layout for N=32.
#include <type_traits>
namespace ffn32 {
constexpr int N=32, H=6656;
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q8_1_mmq)==144);
}
#include "layout.cuh"
#include "stream-k.cuh"
namespace ffn32 {
struct PackedTile { int4 y[2*32*9]; };
struct Tile {
    int4 x[64][17];
    int4 y[2*32*9];
};

template<int B>
__device__ __forceinline__ void unpack(const unsigned *p, int lane, int &a, int &b, float &scale) {
    constexpr int offset=B*17/2;
    const unsigned *q=p+offset;
    if constexpr ((B&1)==0) {
        scale=__half2float(__ushort_as_half((unsigned short)q[0]));
        a=__funnelshift_r(q[lane],q[lane+1],16);
        b=__funnelshift_r(q[lane+4],q[lane+5],16);
    } else {
        scale=__half2float(__ushort_as_half((unsigned short)(q[0]>>16)));
        a=q[1+lane];
        b=q[5+lane];
    }
}

template<int K, int M, bool Fused, bool Split, bool Inspect, bool Packed>
__global__ __launch_bounds__(128,2) void mm(
    const int4 *__restrict__ x, const int4 *__restrict__ gate, const int4 *__restrict__ y,
    float *__restrict__ dst, float *__restrict__ tmp, float *raw_up, float *raw_gate) {
#if __CUDA_ARCH__ == 750
    static_assert(K%256==0 && M%128==0);
    static_assert(!Split || K==H);
    static_assert(ggml_cuda_mmq_get_I(GGML_TYPE_Q8_0,32,false,GGML_PREC_Q8)==128);
    static_assert(ggml_cuda_mmq_get_K_vram(GGML_TYPE_Q8_0,32,false,GGML_PREC_Q8)==256);
    static_assert(!Packed || K==H);
    using Local = typename std::conditional<Packed,PackedTile,Tile>::type;
    __shared__ Local sm;
    const int lane=threadIdx.x, warp=threadIdx.y, t=warp*32+lane;
    constexpr int steps=K/256;
    const muse_mmq::partition<Fused> part(M/128*steps);
    const int first=Split ? part.first : 0;
    const int end=Split ? part.end : steps;
    for (int begin=first;begin<end;) {
        const int it=begin/steps;
        const int stop=min(end,(it+1)*steps);
        const int base=Split ? it*128+part.row : blockIdx.x*(Fused?32:64);
        float sum[4][4]={};
        constexpr int stride=Fused ? 4 : 8;
        const int4 *w=nullptr;
        if constexpr (!Packed) {
            const int4 *left=Fused && (t%32)>=16 ? gate : x;
            // Two groups of 16 lanes read an up row and a gate row.
            const int r=Fused ? t/32 : t/16;
            w=left + ((base+r)*steps+begin%steps)*17+(t%16);
        }
        for (int step=begin;step<stop;++step) {
            const int4 *activation=y+(step%steps)*(2*32*9);
            int4 regs[8];
            half2 scales[8];
            if constexpr (Packed) {
                const Group &group=reinterpret_cast<const Group *>(x)[
                    (base/(Fused?8:16)+warp)*steps+step%steps];
#pragma unroll
                for (int b=0;b<8;++b) {
                    regs[b]=group.q[b][lane];
                    scales[b]=group.d[b][lane/4];
                }
            } else {
#pragma unroll
                for (int i=0;i<8;i++) {
                    sm.x[t/16+8*i][t%16]=w[i*stride*steps*17];
                }
                if (t<64) {
                    const int4 *source=Fused && (t&1) ? gate : x;
                    sm.x[t][16]=source[((base+(Fused?t/2:t))*steps+step%steps)*17+16];
                }
            }
#pragma unroll
            for (int i=0;i<2*32*9;i+=128) {
                if (i+t<2*32*9) sm.y[i+t]=activation[i+t];
            }
            __syncthreads();
#pragma unroll
            for (int b=0;b<8;++b) {
                tile<16,8,int> A;
                float da[2];
                if constexpr (Packed) {
                    const int4 a=regs[b];
                    A.x[0]=a.x; A.x[1]=a.y; A.x[2]=a.z; A.x[3]=a.w;
                    da[0]=__half2float(scales[b].x);
                    da[1]=__half2float(scales[b].y);
                } else {
                    const int row=warp*16+(Fused ? lane/4*2 : lane/4);
                    const auto *a0=(const unsigned *)sm.x[row];
                    const auto *a1=(const unsigned *)sm.x[row+(Fused?1:8)];
                    // Constant-index specializations keep the unpack shifts immediate.
#define LOAD(B) case B: unpack<B>(a0,lane%4,A.x[0],A.x[2],da[0]); unpack<B>(a1,lane%4,A.x[1],A.x[3],da[1]); break
                    switch (b) {LOAD(0); LOAD(1); LOAD(2); LOAD(3); LOAD(4); LOAD(5); LOAD(6); LOAD(7);}
#undef LOAD
                }
                const int *yb=(const int *)sm.y+(b/4)*32*36;
#pragma unroll
                for (int j=0;j<4;++j) {
                    tile<8,8,int> B;
                    tile<16,8,int> C;
                    const int *q=yb+(8*j+lane/4)*36+4+(b%4)*8+lane%4;
                    B.x[0]=q[0]; B.x[1]=q[4];
                    ggml_cuda_mma::mma(C,A,B);
#pragma unroll
                    for (int l=0;l<4;++l) {
                        const int col=8*j+2*(lane%4)+(l%2);
                        const float db=__int_as_float(yb[col*36+b%4]);
                        sum[j][l]+=C.x[l]*da[l/2]*db;
                    }
                }
            }
            __syncthreads();
            if constexpr (!Packed) w+=17;
        }
        const bool partial=Split && stop%steps!=0;
#pragma unroll
        for (int j=0;j<4;++j) {
#pragma unroll
            for (int l=0;l<(Fused?2:4);++l) {
                const int col=j*8+2*(lane%4)+l%2;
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
                    if (Inspect) {raw_up[pos]=sum[j][l]; raw_gate[pos]=sum[j][l+2];}
                    dst[pos]=ggml_cuda_op_glu_single(GGML_GLU_OP_SWIGLU,sum[j][l+2],sum[j][l],0);
                } else if (partial) {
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

template<int K,int M,bool Fused=false,bool Inspect=false,bool Packed=false>
void launch(cudaStream_t s,const void *x,const void *g,const void *y,void *dst,float *tmp,int blocks,
            float *up=nullptr,float *gate=nullptr) {
    if (tmp) {
        mm<K,M,Fused,true,Inspect,Packed><<<blocks*muse_mmq::partition<Fused>::parts,dim3(32,4),0,s>>>(
            (const int4 *)x,(const int4 *)g,(const int4 *)y,(float *)dst,tmp,up,gate);
    } else {
        mm<K,M,Fused,false,Inspect,Packed><<<M/(Fused?32:64),dim3(32,4),0,s>>>(
            (const int4 *)x,(const int4 *)g,(const int4 *)y,(float *)dst,nullptr,up,gate);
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
