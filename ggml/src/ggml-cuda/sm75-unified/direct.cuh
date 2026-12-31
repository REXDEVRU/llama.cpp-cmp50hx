#pragma once
#include "../quantize.cuh"
#include "../sm75-muse.cuh"
#include "slice.cuh"

// Packed specialization of mmq.cu::muse_q8_ffn. A CTA covers 64 rows
// of each matrix and 128 tokens. Each warp owns 8 paired rows.
namespace ffn32 {
template<int M>
__global__ __launch_bounds__(256) void muse_q8_ffn(
        const Group *__restrict__ weights, const int4 *__restrict__ y,
        float *__restrict__ dst, int cols, muse_mmq::slice plan, float * tmp) {
#if __CUDA_ARCH__ == 750
    static_assert(M==6912 || M==6144);
    static_assert(sizeof(block_q8_1_mmq)==144 && sizeof(block_q8_0)==34);
    static_assert(ggml_cuda_mmq_get_K_vram(GGML_TYPE_Q8_0,128,false,GGML_PREC_Q8)==256);
    constexpr int steps=H/256;
    constexpr int vectors=128*9;
    __shared__ int4 act[vectors];
    const int lane=threadIdx.x, warp=threadIdx.y, tid=warp*32+lane;
    const int i=blockIdx.x;
    const bool partial=i>=plan.tiles();
    const auto f=partial ? plan.partial(i-plan.tiles()) : plan.last(i);
    if (partial && f.slot<0) return;
    const int part=blockIdx.y*64+warp*8;
    const int pair=f.row*16+part/8;
    const int col0=f.col*128;
    const Group *base=weights+(M==6912 ? pair : pair/2)*steps;
    float sum[16][4]={};
    // One Q8_1 MMQ slab holds four successive 32-element blocks.
    // The corresponding Group spans two slabs. No weight staging buffer.
    for(int slab=2*f.begin;slab<2*f.end;++slab) {
        const int4 *src=y+(slab*cols+col0)*9;
#pragma unroll
        for(int i=0;i<vectors;i+=256) {
            if(i+tid<vectors) act[i+tid]=src[i+tid];
        }
        tile<16,8,int> A[4];
        float scales[4][2];
#pragma unroll
        for(int k=0;k<4;++k) {
            const int b=4*(slab%2)+k;
            const Group &first=base[slab/2];
            if constexpr(M==6912) {
                const int4 a=first.q[b][lane];
                const half2 d=first.d[b][lane/4];
                A[k].x[0]=a.x; A[k].x[1]=a.y; A[k].x[2]=a.z; A[k].x[3]=a.w;
                scales[k][0]=__half2float(d.x); scales[k][1]=__half2float(d.y);
            } else {
                // CUDA1 packs gate then up. Adjacent warps use opposite
                // halves of the same 16-row group in each matrix.
                const Group &second=base[(M/16)*steps+slab/2];
                const int4 g=first.q[b][lane], u=second.q[b][lane];
                const half2 dg=first.d[b][lane/4], du=second.d[b][lane/4];
                const bool hi=warp&1;
                A[k].x[0]=hi?u.y:u.x; A[k].x[1]=hi?g.y:g.x;
                A[k].x[2]=hi?u.w:u.z; A[k].x[3]=hi?g.w:g.z;
                scales[k][0]=__half2float(hi?du.y:du.x);
                scales[k][1]=__half2float(hi?dg.y:dg.x);
            }
        }
        __syncthreads();
        const int *yb=reinterpret_cast<const int *>(act);
#pragma unroll
        for(int j=0;j<16;++j) {
#pragma unroll
            for(int k=0;k<4;++k) {
                tile<8,8,int> B;
                const int *q=yb+(8*j+lane/4)*36+4+8*k+lane%4;
                B.x[0]=q[0]; B.x[1]=q[4];
                tile<16,8,int> C;
                ggml_cuda_mma::mma(C,A[k],B);
#pragma unroll
                for(int l=0;l<4;++l) {
                    const int col=8*j+2*(lane%4)+l%2;
                    const float db=__int_as_float(yb[col*36+k]);
                    sum[j][l]+=C.x[l]*scales[k][l/2]*db;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int j=0;j<16;++j) {
#pragma unroll
        for(int l=0;l<2;++l) {
            const int col=col0+8*j+2*(lane%4)+l;
            if (f.slot>=0) {
                const int slot=f.slot+(partial ? 0 : 2*plan.extra());
                const int pos=slot*muse_mmq::area+(col-col0)*128+part+lane/4;
                tmp[pos]=sum[j][l];
                tmp[pos+plan.extra()*muse_mmq::area]=sum[j][l+2];
            } else {
                dst[col*M+pair*8+lane/4]=ggml_cuda_op_glu_single(
                    GGML_GLU_OP_SWIGLU,sum[j][l+2],sum[j][l],0.0f);
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Handle the full batch or one of its two overlap slices. The head may alias the input.
// Finish packing the whole slice on this stream before the first write.
inline void direct_slice(ggml_backend_cuda_context &ctx, const Group *packed,
                         const ggml_tensor &x, ggml_tensor &out, int full, int first) {
    constexpr int padded=GGML_PAD(H,MATRIX_ROW_PADDING);
    static_assert(padded==H && H%128==0);
    const int n=x.ne[1], m=out.ne[0];
    GGML_ASSERT(packed && x.ne[0]==H && out.ne[1]==n && x.ne[2]==1 && x.ne[3]==1);
    GGML_ASSERT(out.ne[2]==1 && out.ne[3]==1 && x.type==GGML_TYPE_F32 && out.type==GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(&x) && ggml_is_contiguous(&out));
    GGML_ASSERT(m==6144 || m==6912);
    GGML_ASSERT(ggml_cuda_muse_rows(full));
    GGML_ASSERT((first==0 && (n==full || n==128)) || (first==128 && n==full-first));
    ggml_cuda_pool_alloc<int4> y(ctx.pool(),(H/128*n+128)*9);
    quantize_mmq_q8_1_cuda(x.data,x.type,nullptr,y.get(),GGML_TYPE_Q8_0,H,H,H*n,H*n,H,n,1,1,ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    const bool fused=ggml_cuda_mmq_fusion_is_efficient(GGML_TYPE_Q8_0,GGML_PREC_Q8,m,full,1,ctx.device);
    const auto plan=muse_mmq::schedule(m,H,full,first,n,ggml_cuda_info().devices[ctx.device].nsm,fused);
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (plan.extra()) tmp.alloc(4*plan.extra()*muse_mmq::area);
    const dim3 grid(plan.tiles()+plan.extra(),2), threads(32,8);
    if(m==6144) muse_q8_ffn<6144><<<grid,threads,0,ctx.stream()>>>(packed,y.get(),(float *)out.data,n,plan,tmp.get());
    else        muse_q8_ffn<6912><<<grid,threads,0,ctx.stream()>>>(packed,y.get(),(float *)out.data,n,plan,tmp.get());
    CUDA_CHECK(cudaGetLastError());
    muse_mmq::finish_slice<true>(plan,tmp.get(),(float *)out.data,ctx.stream());
}
}
