"""Use the actual retry method with a minimal context fixture and real meta buffers."""
from pathlib import Path
import subprocess as sp
import tempfile,sys
source=Path('src/llama-context.cpp').read_text()
method=source[source.index('const float * llama_context::df15_full_row('):source.index('const float * llama_df15_full_row(')]
cpp=r'''
#include "ggml-meta-replica.h"
#include <algorithm>
#include <cmath>
#include "llama-ext.h"
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <memory>
#include <vector>
#define LLAMA_LOG_INFO(...) ((void) 0)
constexpr int width = 202048;
struct result {
    ggml_tensor * t;
    ggml_tensor * get_logits() { return t; }
};
struct llama_context {
    bool df15_grammar_ready = true;
    bool df15_snapshot_ready = false;
    std::unique_ptr<ggml_meta_rows, decltype(&ggml_meta_rows_free)> df15_snapshot{ggml_meta_rows_new(), ggml_meta_rows_free};
    result * gf_res_prev_active = nullptr;
    struct { float * data; size_t size; } logits;
    std::vector<int> df7_rows, output_ids;
    unsigned n_outputs = 32;
    int df7_width = 20;
    struct { struct { int n_tokens() const { return width; } } vocab; } model;
    uint32_t df15_rows_read = 0;
    struct { size_t logits_out = 0; } decode_io;
    const float * df15_full_row(int);
};
'''
cpp+=method
def function(signature):
    start=source.index(signature)
    return source[start:source.index('\n}',start)+3]
cpp+=function('static bool df15_match_top_k(')
cpp+=function('static bool df7_merge(')
cpp+=r'''
// Only substitute the submission and wait on CPU. Poison the host pairs
// until wait, while keeping real TP3 snapshot and full-matrix restoration.
static bool use_cuda, inflight;
static int waits;
static std::vector<ggml_topk_pair> pairs(16*3*21);
static int submit_test(ggml_meta_rows * saved, ggml_backend_t b, ggml_tensor * t, int stride) {
    if (use_cuda) return ggml_meta_rows_topk_async(saved,b,t,stride);
    assert(stride==21 && !inflight);
    if (!ggml_meta_rows_save_async(saved,b,t)) return 0;
    ggml_backend_synchronize(b);
    inflight=true;
    std::fill(pairs.begin(),pairs.end(),ggml_topk_pair{-1,NAN});
    return 3;
}
static const void * wait_test(ggml_meta_rows * saved) {
    ++waits;
    if (use_cuda) return ggml_meta_rows_wait(saved);
    assert(inflight);
    inflight=false;
    std::vector<float> row(width);
    for(int r=0;r<16;r++) {
        assert(ggml_meta_rows_get(saved,r,row.data(),width));
        const int end[] = {width/4,width/4+width/3,width};
        for(int j=0;j<3;j++) for(int c=0;c<21;c++) {
            int id=end[j]-1-c;
            pairs[(j*16+r)*21+c]={id,row[id]};
        }
    }
    return pairs.data();
}
#define ggml_meta_rows_topk_async submit_test
#define ggml_meta_rows_wait wait_test
'''
cpp+=source[source.index('struct df15_pending_topk {'):source.index('int llama_context::decode(')]
cpp+=r'''
#undef ggml_meta_rows_topk_async
#undef ggml_meta_rows_wait
static void deferred(ggml_meta_rows * saved,ggml_backend_t b,ggml_tensor * src,
                     const std::vector<float> & logits) {
    std::vector<float> out(logits.size(),-1), overwrite(logits.size(),-2);
    std::vector<llama_token_data> result;
    std::vector<llama_token> suppress;
    const int before=waits;
    for(int mode=0;mode<5;mode++) {
        // The previous test queued a write beyond the top-k event. Drain
        // it before resetting the source on the synchronous upload stream.
        ggml_backend_synchronize(b);
        // success, suppression, abort, boundary tie, audit
        std::vector<float> input=logits;
        if(mode==3) input[16*width-21]=input[16*width-20];
        ggml_backend_tensor_set(src,input.data(),0,ggml_nbytes(src));
        llama_decode_io io;
        llama_df15_async_stats stats;
        df15_pending_topk job;
        assert(job.submit(saved,b,src,20,io));
        assert(io.logits_out==8064 && waits==before+mode);
        if (use_cuda) {
            assert(!ggml_meta_rows_topk_async(saved,b,src,21));
            assert(!ggml_meta_rows_save_async(saved,b,src));
            assert(!ggml_meta_rows_get(saved,0,out.data(),width));
            assert(!ggml_meta_rows_restore(saved,out.data(),width));
        }
        std::fill(out.begin(),out.end(),-1);
        ggml_backend_tensor_set_async(b,src,overwrite.data(),0,ggml_nbytes(src));
        if(mode==2) continue;
        result.clear();
        suppress.clear();
        if(mode==1) suppress.push_back(width-1);
        if(mode==4) out=input;
        assert(job.finish(20,width,out.data(),result,suppress,io,stats,mode==4));
        assert(waits==before+mode+1 && stats.deferred);
        assert(!ggml_meta_rows_wait(saved));
        if(mode==1 || mode==3) {
            assert(result.empty() && out==input);
            assert(io.logits_out==8064+ggml_nbytes(src));
        } else {
            assert(result.size()==320 && df15_match_top_k(input.data(),width,20,result));
            assert(io.logits_out==8064);
        }
    }
    ggml_backend_synchronize(b);
    assert(waits==before+5);
    // Invalid pairs and non-finite logits reject the entire prefix.
    std::vector<ggml_topk_pair> bad(16*3*21);
    for(int r=0;r<16;r++) for(int j=0;j<3;j++) for(int c=0;c<21;c++) {
        int id=j*21+c;
        bad[(j*16+r)*21+c]={id,float(id)};
    }
    result.clear();
    assert(df7_merge(3,20,16,width,bad.data(),result,suppress) && result.size()==320);
    for(auto invalid : {ggml_topk_pair{width,1},ggml_topk_pair{-1,1},ggml_topk_pair{0,NAN}}) {
        bad.back()=invalid;
        result.clear();
        assert(!df7_merge(3,20,16,width,bad.data(),result,suppress) && result.empty());
    }
}
'''
cpp+=r'''
static ggml_backend_meta_split_state split(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state s = {};
    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
    s.n_segments = s.nr[0] = 1;
    s.ne[0] = t->ne[0]/4;
    s.ne[1] = t->ne[0]/3;
    s.ne[2] = t->ne[0] - s.ne[0] - s.ne[1];
    return s;
}
int main(int argc, char **) {
    ggml_backend_load_all();
    auto cpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    assert(cpu);
    ggml_backend_dev_t devs[] = { cpu,cpu,cpu };
    const bool cuda=use_cuda=argc==2;
    if (cuda) {
        for (int i=0;i<3;i++) {
            char name[16];
            std::snprintf(name,sizeof(name),"CUDA%d",i);
            devs[i]=ggml_backend_dev_by_name(name);
            assert(devs[i]);
        }
    }
    auto backend=ggml_backend_dev_init(ggml_backend_meta_device(devs,3,split,nullptr),nullptr);
    assert(backend);
    int snapshots = 0;
    for (int rows : {2, 15, 16, 32}) {
        auto ctx=ggml_init({1<<20, nullptr, true});
        auto src=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,rows);
        ggml_set_output(src);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
        assert(buf);
        result res{src};
        llama_context x;
        std::vector<float> logits(width*rows), out(width*rows,-1);
        x.n_outputs=rows;
        x.logits={out.data(),out.size()};
        x.output_ids.resize(rows);
        std::iota(x.output_ids.begin(),x.output_ids.end(),0);
        x.df7_rows.resize(rows*20);
        for (int pass=0;pass<2;++pass) {
            std::iota(logits.begin(),logits.end(),float(pass*width*rows));
            ggml_backend_tensor_set(src,logits.data(),0,ggml_nbytes(src));
            x.df15_snapshot_ready=false;
            x.df15_rows_read=0;
            x.decode_io.logits_out=0;
            x.gf_res_prev_active=nullptr;
            assert(!x.df15_full_row(0));
            x.gf_res_prev_active=&res;
            x.df15_grammar_ready=false;
            assert(!x.df15_full_row(0));
            x.df15_grammar_ready=true;
            std::swap(x.output_ids[0],x.output_ids[1]);
            assert(!x.df15_full_row(0));
            std::swap(x.output_ids[0],x.output_ids[1]);
            assert(!x.df15_full_row(rows) && !x.df15_full_row(-rows-1));
            assert(!x.decode_io.logits_out);
            for (int i=rows-1;i>=0;--i) {
                auto p=x.df15_full_row(i-rows);
                assert(p && std::memcmp(p,logits.data()+width*i,width*sizeof(float))==0);
                assert(x.df15_full_row(i)==p);
                assert(x.decode_io.logits_out==size_t(rows-i)*width*sizeof(float));
            }
            auto * saved=x.df15_snapshot.get();
            assert(!ggml_meta_rows_get(saved,0,out.data(),width));
            assert(ggml_meta_rows_save_async(saved,backend,src)==(rows==16));
            if (rows!=16) continue;
            if (cuda) {
                std::vector<ggml_topk_pair> scratch(16*3*21);
                assert(ggml_backend_meta_topk(backend,src,21,scratch.data(),scratch.size()*sizeof(scratch[0]))==3);
            } else {
                ggml_backend_synchronize(backend);
            }
            // The prompt-only graph has replaced every byte of the original output.
            std::fill(out.begin(),out.end(),-1.0f);
            ggml_backend_tensor_set(src,out.data(),0,ggml_nbytes(src));
            x.gf_res_prev_active=nullptr;
            x.df15_snapshot_ready=true;
            x.df15_rows_read=0;
            x.decode_io.logits_out=0;
            assert(!ggml_meta_rows_get(saved,16,out.data(),width));
            assert(!ggml_meta_rows_get(saved,0,out.data(),width-1));
            for (int i=0;i<rows;++i) {
                auto p=x.df15_full_row(i);
                assert(p && std::memcmp(p,logits.data()+width*i,width*sizeof(float))==0);
                assert(x.df15_full_row(i-rows)==p);
                assert(x.decode_io.logits_out==size_t(i+1)*width*sizeof(float));
                ++snapshots;
            }
            x.df15_grammar_ready=false;
            assert(!x.df15_full_row(0));
            x.df15_grammar_ready=true;
            if (!cuda) assert(!ggml_meta_rows_topk_async(saved,backend,src,21));
            deferred(saved,backend,src,logits);
            assert(!ggml_meta_rows_save_async(saved,backend,nullptr));
            assert(!ggml_meta_rows_get(saved,0,out.data(),width));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    assert(snapshots==32 && waits==10);
    std::printf("PASS %s deferred merge, full restore, tie, suppression, audit, abort, reuse, invalid pairs\n",
                cuda?"CUDA":"CPU simulated wait");
    std::puts("PASS mixed snapshot 32 rows after reuse and invalidation");
    ggml_backend_free(backend);
    std::printf("PASS %s meta 3 uneven shards, 130 rows, negative indices, read-once, new outputs, invalid mappings\n",cuda?"CUDA":"CPU");
}
'''
with tempfile.TemporaryDirectory() as d:
    b=sys.argv[1]
    exe=d+'/rows'
    sp.run(['c++','-std=c++17','-O1','-fsanitize=undefined','-fno-sanitize-recover=all','-Iggml/include','-Iinclude','-Isrc','-x','c++','-','-L'+b,'-Wl,-rpath,'+b,'-lggml','-lggml-base','-o',exe],input=cpp,text=True,check=True)
    if sys.argv[2:] not in ([],['--cuda']):
        raise ValueError('expected bin directory and optional --cuda')
    sp.run([exe,*sys.argv[2:]],check=True)
