#include "sm75-unified.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-impl.h"
#include "mm.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "sm75-muse.cuh"
#include "sm75-unified/partition.h"
#include "sm75-unified/ffn32.cuh"
#include "sm75-unified/gate1.cuh"
#include "sm75-unified/gate16.cuh"
#include "sm75-unified/direct.cuh"
#include "sm75-unified/restore.cuh"

char muse_gate_tag, muse_up_tag;
using ffn32::Group;
using ffn32::H;

// Static weights own the two adjacent halves of a single immutable layout.
// Mark the actual local tensors only after GPU writes have completed.
bool muse_pack_pair(ggml_tensor * g, ggml_tensor * u, int d, bool commit) {
    const int m = d == 1 ? 6144 : 6912;
    if (d < 0 || d >= 3 || ggml_backend_cuda_get_device_count() != 3 ||
        !g || !u || !g->buffer || g->buffer != u->buffer ||
        ggml_backend_buffer_get_type(g->buffer) != ggml_backend_cuda_buffer_type(d) ||
        !g->data || (uintptr_t)g->data % 16 || (char *)g->data + ggml_nbytes(g) != u->data) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[d];
    if (dev.cc != 750 || dev.nsm <= 0 || ggml_cuda_highest_compiled_arch(dev.cc) != 750) return false;
    for (auto * t : { g, u }) {
        if (t->op != GGML_OP_NONE || t->extra || t->view_src || t->type != GGML_TYPE_Q8_0 ||
            !ggml_is_matrix(t) || !ggml_is_contiguous(t) || t->ne[0] != H || t->ne[1] != m) return false;
    }
    if (!commit) return true;
    const int old = ggml_cuda_get_device();
    ggml_cuda_set_device(d);
    const auto stream = cudaStreamPerThread;
    const size_t bytes = 2*ggml_nbytes(g);
    Group * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp,bytes));
    const auto threads = dim3(32,8);
    if (d == 1) {
        const dim3 grid(H/256,m/16);
        ffn32::reorder<false><<<grid,threads,0,stream>>>((const char *)g->data,nullptr,tmp);
        ffn32::reorder<false><<<grid,threads,0,stream>>>((const char *)u->data,nullptr,tmp+(m/16)*(H/256));
    } else {
        ffn32::reorder<true><<<dim3(H/256,m/8),threads,0,stream>>>((const char *)u->data,(const char *)g->data,tmp);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(g->data,tmp,bytes,cudaMemcpyDeviceToDevice,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    ggml_cuda_set_device(old);
    g->extra=&muse_gate_tag;
    u->extra=&muse_up_tag;
    return true;
}

static const Group * muse_base(const ggml_tensor * t) {
    GGML_ASSERT(muse_packed(t));
    return (const Group *)((const char *)t->data - (t->extra==&muse_up_tag ? ggml_nbytes(t) : 0));
}

static const Group * muse_weights(ggml_tensor * g, ggml_tensor * u) {
    GGML_ASSERT(g->extra==&muse_gate_tag && u->extra==&muse_up_tag && muse_base(g)==muse_base(u));
    return muse_base(g);
}

void muse_slice(ggml_backend_cuda_context & ctx, ggml_tensor * g, ggml_tensor * u,
                const ggml_tensor & x, ggml_tensor & out, int full, int first) {
    ffn32::direct_slice(ctx,muse_weights(g,u),x,out,full,first);
}

// Keep temporary Q8_0 storage alive until all consumers have been submitted.
// The CUDA pool and all operations use the current stream, including in graphs.
static void muse_native(cudaStream_t s, const ggml_tensor * t, char * gate, char * up) {
    const auto * packed=muse_base(t);
    const int m=t->ne[1];
    const dim3 threads(32,8);
    if (m==6144) {
        const dim3 grid(H/256,m/16);
        ffn32::restore<false><<<grid,threads,0,s>>>(packed,gate,nullptr);
        ffn32::restore<false><<<grid,threads,0,s>>>(packed+(m/16)*(H/256),up,nullptr);
    } else {
        ffn32::restore<true><<<dim3(H/256,m/8),threads,0,s>>>(packed,up,gate);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Diagnostic exports still see native Q8_0. Only reads use this slow path.
void muse_read(cudaStream_t stream, const ggml_tensor * t, void * dst, size_t offset,
               size_t size, size_t count, size_t pitch, size_t dst_pitch) {
    const size_t bytes=ggml_nbytes(t);
    GGML_ASSERT(count && size && offset<=bytes && size<=bytes-offset);
    GGML_ASSERT(count==1 || (pitch>=size && count-1<=(bytes-offset-size)/pitch));
    char * native=nullptr;
    CUDA_CHECK(cudaMalloc(&native,2*bytes));
    muse_native(stream,t,native,native+bytes);
    const char * src=native+(t->extra==&muse_up_tag ? bytes : 0)+offset;
    for (size_t i=0; i<count; ++i) {
        CUDA_CHECK(cudaMemcpyAsync((char *)dst+i*dst_pitch,src+i*pitch,size,cudaMemcpyDeviceToHost,stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(native));
}

void muse_single(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    ggml_tensor w=*node->src[0], op=*node;
    const size_t bytes=ggml_nbytes(&w);
    ggml_cuda_pool_alloc<char> native(ctx.pool(),2*bytes);
    muse_native(ctx.stream(),&w,native.get(),native.get()+bytes);
    w.data=native.get()+(w.extra==&muse_up_tag ? bytes : 0);
    w.extra=nullptr;
    op.src[0]=&w;
    ggml_cuda_op_mul_mat(ctx,&op);
}

void muse_pair(ggml_backend_cuda_context & ctx, ggml_tensor * g, ggml_tensor * u,
               ggml_tensor * glu, bool fuse_mmq, bool mmvq) {
    const Group * weights=muse_weights(g->src[0],u->src[0]);
    const int n=glu->ne[1], m=glu->ne[0];
    const auto s=ctx.stream();
    auto * x=u->src[1];
    const bool q8=ggml_cuda_mmq_get_prec_src1(GGML_TYPE_Q8_0,ggml_prec_get_src(u,1),750)==GGML_PREC_Q8;
    if (q8 && ggml_cuda_muse_rows(n) && ggml_cuda_muse_can_slice(u,ctx.device)) {
        ffn32::direct_slice(ctx,weights,*x,*glu,n,0);
        return;
    }
    if ((n!=1 && n!=16 && n!=32) || !q8) {
        const size_t bytes=ggml_nbytes(g->src[0]);
        ggml_cuda_pool_alloc<char> native(ctx.pool(),2*bytes);
        ggml_tensor wg=*g->src[0], wu=*u->src[0];
        muse_native(s,&wg,native.get(),native.get()+bytes);
        wg.data=native.get(); wu.data=native.get()+bytes;
        wg.extra=wu.extra=nullptr;
        if (fuse_mmq || mmvq) {
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate=&wg;
            fusion.glu_op=GGML_GLU_OP_SWIGLU;
            fusion.prec_src1=ggml_prec_get_src(u,1);
            if (fuse_mmq) ggml_cuda_mul_mat_q(ctx,&wu,x,nullptr,glu,&fusion);
            else ggml_cuda_mul_mat_vec_q(ctx,&wu,x,nullptr,glu,&fusion);
        } else {
            ggml_tensor a=*g,b=*u,c=*glu;
            ggml_cuda_pool_alloc<float> raw(ctx.pool(),2*m*n);
            a.data=raw.get(); b.data=raw.get()+m*n;
            c.src[0]=&a; c.src[1]=&b;
            a.src[0]=&wg; b.src[0]=&wu;
            ggml_cuda_op_mul_mat(ctx,&a);
            ggml_cuda_op_mul_mat(ctx,&b);
            ggml_cuda_op_swiglu(ctx,&c);
        }
        return;
    }
    // A fused allocation may reuse intermediate tensors. Finish any
    // partial gate/up sums in private buffers before the nonlinearity.
    const bool mid=m==6144;
    const int tiles=m/128;
    // fuse_mmq already includes the paired tile efficiency check. Only
    // separate matmuls use the regular, full-height Stream-K partition.
    const int blocks=(n==1 || fuse_mmq) ? tiles :
        muse_mmq::blocks(tiles,H/256,ggml_cuda_info().devices[ctx.device].nsm);
    const bool split=tiles%blocks!=0;
    const bool separate=mid || split;
    ggml_cuda_pool_alloc<float> raw(ctx.pool());
    float * gate=separate ? raw.alloc(2*m*n) : nullptr;
    float * up=separate ? gate+m*n : nullptr;
    if (n==1) {
        ggml_cuda_pool_alloc<block_q8_1> y(ctx.pool());
        const auto * q=static_cast<const block_q8_1 *>(ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1));
        if (!q) {
            q=y.alloc(H/32);
            quantize_row_q8_1_cuda(x->data,GGML_TYPE_F32,y.get(),H,H,H,H,H,1,1,1,s);
        }
        if (mid) direct1::launch<true,false>(s,weights,q,glu->data,up,gate);
        else direct1::launch<false,false>(s,weights,q,glu->data,nullptr,nullptr);
    } else {
        ggml_cuda_pool_alloc<int> y(ctx.pool(),(H/128*n+128)*36);
        ggml_cuda_pool_alloc<float> fix(ctx.pool());
        quantize_mmq_q8_1_cuda(x->data,GGML_TYPE_F32,nullptr,y.get(),GGML_TYPE_Q8_0,
                               H,H,H*n,H*n,H,n,1,1,s);
        if (split) {
            fix.alloc((mid ? 1 : 2)*blocks*n*128);
        }
        if (mid) {
            const auto * upper=weights+(m/16)*(H/256);
            if (n==16) {
                direct16::launch<false>(s,weights,y.get(),gate,fix.get(),blocks);
                direct16::launch<false>(s,upper,y.get(),up,fix.get(),blocks);
            } else {
                ffn32::launch<H,6144,false,false,true>(s,weights,nullptr,y.get(),gate,fix.get(),blocks);
                ffn32::launch<H,6144,false,false,true>(s,upper,nullptr,y.get(),up,fix.get(),blocks);
            }
        } else if (n==16) {
            direct16::launch<true>(s,weights,y.get(),glu->data,fix.get(),blocks,up,gate);
        } else {
            ffn32::launch<H,6912,true,false,true>(s,weights,nullptr,y.get(),glu->data,fix.get(),blocks,up,gate);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (separate) {
        auto a=*g,b=*u,c=*glu;
        a.data=gate; b.data=up;
        c.src[0]=&a; c.src[1]=&b;
        ggml_cuda_op_swiglu(ctx,&c);
    }
}
#endif
