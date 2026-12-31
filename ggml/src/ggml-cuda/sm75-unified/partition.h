#pragma once
#include <cstdint>

// Dense, non-indexed MMQ on Turing. Match launch_mul_mat_q's wave
// efficiency rule. All tile counts and K chunks are positive.
namespace muse_mmq {
inline int blocks(int tiles, int chunks, int sm) {
    const int64_t waves = (tiles + int64_t(sm) - 1) / sm;
    const int work = tiles * chunks;
    if (100LL * tiles >= 90LL * waves * sm) {
        return tiles;
    }
    return sm < work ? sm : work;
}
}

#ifdef __CUDACC__
#define MUSE_HD __host__ __device__
#else
#define MUSE_HD
#endif

namespace muse_mmq {
// MMQ numbers column tiles first. Restrict its original K intervals to
// one column slice. A slot identifies the boundary after a partial sum.
struct fragment {
    int row, col, begin, end, slot;
};

struct slice {
    int rows, cols, offset, width, chunks, count;

    MUSE_HD int tiles() const { return rows*width; }
    MUSE_HD int extra() const { return count-1; }
    MUSE_HD int work() const { return rows*cols*chunks; }
    MUSE_HD int cut(int i) const { return i*work()/count; }

    // One final fragment per output tile. Only split tiles need a slot.
    MUSE_HD fragment last(int i) const {
        const int row = i/width, col = i%width;
        const int tile = row*cols + offset + col;
        const int owner = ((tile+1)*chunks*count-1)/work();
        const int k = cut(owner)-tile*chunks;
        return {row,col,k>0 ? k : 0,chunks,k>0 ? owner-1 : -1};
    }

    // Extra work exists only for a cut strictly inside a local tile.
    MUSE_HD fragment partial(int slot) const {
        const int stop = cut(slot+1);
        const int tile = stop/chunks;
        const int col = tile%cols-offset;
        const int start = cut(slot)-tile*chunks;
        const int k = stop%chunks;
        return {tile/cols,col,start>0 ? start : 0,k,
                k && col>=0 && col<width ? slot : -1};
    }
};

inline slice schedule(int m, int k, int full, int first, int n, int sm, bool fused) {
    const int tiles = (m/128)*(full/128);
    const int count = fused ? tiles : blocks(tiles,k/256,sm);
    return {m/128,full/128,first/128,n/128,k/256,tiles%count ? count : 1};
}
}
#undef MUSE_HD
