#pragma once
namespace ffn32 {
// Inverse of reorder. Build 16 original rows of eight Q8_0 blocks in shared
// memory, then copy 17 aligned vectors per row into standard GGML tensors.
template<bool Fused>
__global__ void restore(const Group *src, char *first, char *second) {
    __shared__ int4 rows[16][17];
    const int lane=threadIdx.x, b=threadIdx.y, r=lane/4;
    const auto &tile=src[blockIdx.y*(H/256)+blockIdx.x];
    const int4 q=tile.q[b][lane];
    const int i=2+(lane%4)*4;
    char *a=(char *)rows[r]+34*b;
    char *z=(char *)rows[r+8]+34*b;
    memcpy(a+i,&q.x,4); memcpy(z+i,&q.y,4);
    memcpy(a+i+16,&q.z,4); memcpy(z+i+16,&q.w,4);
    if(lane%4==0) {
        const half2 scale=tile.d[b][r];
        memcpy(a,&scale.x,2); memcpy(z,&scale.y,2);
    }
    __syncthreads();
    const int t=b*32+lane, row=t/16;
    char *dst=Fused && row>=8 ? second : first;
    const int wrow=blockIdx.y*(Fused?8:16)+(Fused?row%8:row);
    int4 *out=(int4 *)dst+(wrow*(H/256)+blockIdx.x)*17;
    out[t%16]=rows[row][t%16];
    if(t%16==0) out[16]=rows[row][16];
}
}
