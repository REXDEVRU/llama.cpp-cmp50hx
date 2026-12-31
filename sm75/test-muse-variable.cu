#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "mm.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include "sm75-muse.cuh"
#include "sm75-unified.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Run in fresh processes, with the same deterministic Q8_0 and F32 inputs.
// Compare every output byte across the native and packed launches.
#define CHECK(ok) do { if (!(ok)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#ok); exit(2); } } while (0)
int main(int argc, char ** argv) {
    CHECK(argc==2);
    const bool packed=strcmp(argv[1],"packed")==0;
    CHECK(packed || !strcmp(argv[1],"native"));
    constexpr int H=6656;
    for (int d=0; d<3; ++d) {
        ggml_cuda_set_device(d);
        auto gpu=ggml_backend_cuda_init(d);
        CHECK(gpu);
        auto & ctx=*static_cast<ggml_backend_cuda_context *>(gpu->context);
        const int m=d==1 ? 6144 : 6912;
        auto c=ggml_init({4<<20,nullptr,true});
        auto wg=ggml_new_tensor_2d(c,GGML_TYPE_Q8_0,H,m);
        auto wu=ggml_new_tensor_2d(c,GGML_TYPE_Q8_0,H,m);
        auto wd=ggml_new_tensor_2d(c,GGML_TYPE_Q8_0,m,H);
        auto wo=ggml_new_tensor_2d(c,GGML_TYPE_Q8_0,2048,H);
        auto x=ggml_new_tensor_2d(c,GGML_TYPE_F32,H,768);
        auto a=ggml_new_tensor_2d(c,GGML_TYPE_F32,2048,768);
        auto proj=ggml_mul_mat(c,wo,a);
        auto g=ggml_mul_mat(c,wg,x);
        auto u=ggml_mul_mat(c,wu,x);
        auto glu=ggml_swiglu_split(c,g,u);
        auto down=ggml_mul_mat(c,wd,glu);
        auto buf=ggml_backend_alloc_ctx_tensors(c,gpu);
        CHECK(buf);
        std::mt19937 rng(17331+d);
        for (auto w : {wg,wu,wd,wo}) {
            std::vector<unsigned char> weights(ggml_nbytes(w));
            for (size_t i=0;i<weights.size();i+=34) {
                uint16_t scale=0x0c00+(rng()%2048);
                memcpy(weights.data()+i,&scale,2);
                for (int j=2;j<34;j+=4) {
                    const unsigned bits=rng();
                    for (int k=0;k<4;++k) {
                        unsigned char v=bits>>(8*k);
                        weights[i+j+k]=v==128 ? 129 : v;
                    }
                }
            }
            ggml_backend_tensor_set(w,weights.data(),0,weights.size());
        }
        if (packed) CHECK(muse_pack_pair(wg,wu,d,true));
        for (int n : {1,16,32,512,640,768}) {
            for (auto t : {x,a,proj,g,u,glu,down}) {
                t->ne[1]=n;
                t->nb[3]=t->nb[2]=n*t->nb[1];
                CUDA_CHECK(cudaMemsetAsync(t->data,0xff,ggml_nbytes(t),ctx.stream()));
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            for (auto t : {x,a}) {
                std::vector<float> act(ggml_nelements(t));
                for (float & v:act) v=std::uniform_real_distribution<float>(-1,1)(rng);
                ggml_backend_tensor_set(t,act.data(),0,ggml_nbytes(t));
            }
            auto emit=[&](const char * name,ggml_tensor * t) {
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                std::vector<float> data(ggml_nelements(t));
                ggml_backend_tensor_get(t,data.data(),0,ggml_nbytes(t));
                for (float f:data) CHECK(std::isfinite(f));
                printf("%d %d %s %zu\n",d,n,name,ggml_nbytes(t));
                CHECK(fwrite(data.data(),1,ggml_nbytes(t),stdout)==ggml_nbytes(t));
            };
            const bool fused=n>1 && ggml_cuda_mmq_fusion_is_efficient(GGML_TYPE_Q8_0,GGML_PREC_Q8,m,n,1,d);
            if (packed) {
                muse_pair(ctx,g,u,glu,fused,n==1);
            } else if (fused || n==1) {
                ggml_cuda_mm_fusion_args_host fusion{};
                fusion.gate=wg;
                fusion.glu_op=GGML_GLU_OP_SWIGLU;
                fusion.prec_src1=GGML_PREC_Q8;
                if (n==1) ggml_cuda_mul_mat_vec_q(ctx,wu,x,nullptr,glu,&fusion);
                else ggml_cuda_mul_mat_q(ctx,wu,x,nullptr,glu,&fusion);
            } else {
                ggml_cuda_mul_mat_q(ctx,wg,x,nullptr,g);
                ggml_cuda_mul_mat_q(ctx,wu,x,nullptr,u);
                ggml_cuda_op_swiglu(ctx,glu);
            }
            emit("glu",glu);
            if (n>=512) {
                if (packed) {
                    CUDA_CHECK(cudaMemsetAsync(glu->data,0xff,ggml_nbytes(glu),ctx.stream()));
                    for (int first : {0,128}) {
                        const int count=first ? n-first : 128;
                        auto act=*x, out=*glu;
                        for (auto t : {&act,&out}) {
                            t->data=(char *)t->data+first*t->nb[1];
                            t->ne[1]=count;
                            t->nb[2]=t->nb[3]=count*t->nb[1];
                        }
                        muse_slice(ctx,wg,wu,act,out,n,first);
                        ggml_cuda_muse_proj_slice(ctx,proj,first,count);
                    }
                } else {
                    ggml_cuda_mul_mat_q(ctx,wo,a,nullptr,proj);
                }
                emit("sliced",glu);
                emit("attention",proj);
            }
            if (n==1) ggml_cuda_mul_mat_vec_q(ctx,wd,glu,nullptr,down);
            else ggml_cuda_mul_mat_q(ctx,wd,glu,nullptr,down);
            emit("down",down);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c);
        ggml_backend_free(gpu);
    }
    return fflush(stdout)==0 ? 0 : 1;
}
