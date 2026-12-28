#pragma once
// Each group stores exactly 16 rows x 8 Q8_0 blocks. Lane i reads
// one aligned int4 per K block in the native order of the IMMA operand.
namespace ffn32 {
struct Group {
    int4 q[8][32];
    half2 d[8][8];
};
static_assert(sizeof(Group)==16*8*34 && alignof(Group)>=16);
static_assert(H==26*256);

__device__ __forceinline__ int read_word(const char *p) {
    int word;
    memcpy(&word,p,sizeof(word));
    return word;
}

// For the fused path pair up[row] with gate[row]. For the middle rank
// pack gate and up separately, pairing rows r and r+8 within a warp.
template<bool Fused>
__global__ void reorder(const char *x,const char *g,Group *dst) {
    const int b=threadIdx.y, lane=threadIdx.x;
    const int row=blockIdx.y*(Fused?8:16)+lane/4;
    const int off=(row*(H/32)+blockIdx.x*8+b)*34;
    const char *u=x+off;
    const char *v=Fused ? g+off : u+8*(H/32)*34;
    const int i=2+(lane%4)*4;
    auto &tile=dst[blockIdx.y*(H/256)+blockIdx.x];
    tile.q[b][lane]=make_int4(read_word(u+i),read_word(v+i),read_word(u+i+16),read_word(v+i+16));
    if (lane%4==0) {
        half2 scales;
        memcpy(&scales.x,u,2);
        memcpy(&scales.y,v,2);
        tile.d[b][lane/4]=scales;
    }
}
}
