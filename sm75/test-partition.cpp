#include "../ggml/src/ggml-cuda/sm75-unified/partition.h"
#include <cassert>
#include <cstdio>
#include <vector>

// Derive the reference fragments directly from the native K-block loop.
static void check(int m, int k, int n, int sm, bool fused) {
    const int tiles = (m/128)*(n/128), steps = k/256;
    const int grid = fused || 100*tiles/(sm*((tiles+sm-1)/sm))>=90 ?
        tiles : std::min(sm,tiles*steps);
    assert(fused || muse_mmq::blocks(tiles,steps,sm)==grid);
    if (n<128) return;
    std::vector<std::vector<int>> ends(tiles);
    for (int i=0;i<grid;++i) {
        const int from=(i*tiles*(k/32)/grid)/8;
        const int stop=((i+1)*tiles*(k/32)/grid)/8;
        for (int p=from;p<stop;) {
            const int tile=p/steps;
            p=std::min(stop,(tile+1)*steps);
            ends[tile].push_back(p-tile*steps);
        }
    }
    for (int first : {0,128}) {
        const auto plan=muse_mmq::schedule(m,k,n,first,first?n-first:128,sm,fused);
        int parts=0;
        for (int i=0;i<plan.tiles();++i) {
            const auto f=plan.last(i);
            assert(f.row==i/plan.width && f.col==i%plan.width);
            const auto & ref=ends[f.row*plan.cols+plan.offset+f.col];
            int end=steps;
            auto x=f;
            for (int j=int(ref.size())-1;j>=0;--j) {
                assert(x.end==end && x.end==ref[j]);
                assert(x.begin==(j ? ref[j-1] : 0));
                if (!j) break;
                const int slot=f.slot-(int(ref.size())-1-j);
                assert(slot>=0 && slot<plan.extra());
                end=x.begin;
                x=plan.partial(slot);
                assert(x.slot==slot && x.row==f.row && x.col==f.col);
                assert((plan.cut(slot+2)-plan.cut(slot+1)>=steps-x.end)==(slot==f.slot));
                ++parts;
            }
            assert((f.slot<0)==(ref.size()==1));
        }
        for (int i=0;i<plan.extra();++i) parts-=plan.partial(i).slot>=0;
        assert(parts==0);
    }
}

int main() {
    for (int sm=1;sm<=512;++sm) {
        for (int n : {512,640,768}) {
            for (int m : {6144,6912}) {
                check(m,6656,n,sm,false);
                check(m,6656,n,sm,true);
            }
            for (int k : {2048,6144,6912}) check(6656,k,n,sm,false);
        }
        for (int m : {6144,6912}) {
            const int tiles=m/128, steps=6656/256;
            const int count=muse_mmq::blocks(tiles,steps,sm);
            for (int b=0;b<=count;++b) {
                assert(b*(tiles*steps)/count==(b*tiles*(6656/32)/count)/8);
            }
        }
    }
    puts("PASS native K ranges, both slices, fixup order and coverage");
}
