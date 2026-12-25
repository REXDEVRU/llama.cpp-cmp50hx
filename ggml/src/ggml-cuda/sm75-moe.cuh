#pragma once

// Each warp sees the same ID. Pair consecutive occurrences in token/rank order.
// Return self for a singleton and -1 for the second member of a pair.
static __device__ __forceinline__ int sm75_partner(const int * ids, int stride, int tokens, int id, int self) {
    const int lane = threadIdx.x;
    const int rank = lane % 8;
    const int token = lane / 8;
    const unsigned lo = __ballot_sync(0xffffffffu, ids[token*stride + rank] == id);
    const unsigned hi = __ballot_sync(0xffffffffu, token + 4 < tokens && ids[(token + 4)*stride + rank] == id);
    const unsigned long long mask = lo | ((unsigned long long) hi << 32);
    const unsigned long long bit = 1ull << self;
    if (__popcll(mask & (bit - 1)) & 1) {
        return -1;
    }
    const auto rest = mask & ~(bit | (bit - 1));
    return rest ? __ffsll(rest) - 1 : self;
}

// Decode each weight once for both Q8_1 vectors. Preserve the two partial
// integer sums, block scaling and K order of vec_dot_q6_K_q8_1.
static __device__ __forceinline__ float2 sm75_pair_dot(const block_q6_K & w, const block_q8_1 * a,
                                                      const block_q8_1 * b, int iqs) {
    const int group = iqs / 16;
    const int part = iqs / 8 % 2;
    const int col = iqs % 8;
    float2 sum = {};
    int lo[2], hi[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        lo[j] = get_int_b2(w.ql, iqs + j);
        hi[j] = get_int_b2(w.qh, group*8 + col + j) >> (2*part);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int iy = group*4 + part + 2*i;
        const int sc = w.scales[group*8 + (iqs % 16)/4 + 4*i];
        int x = 0, y = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned v = ((unsigned(lo[j]) >> (4*i)) & 0x0f0f0f0fu) |
                               (((unsigned(hi[j]) >> (4*i)) << 4) & 0x30303030u);
            const int q = int((v + 0x60606060u) ^ 0x80808080u);
            x = ggml_cuda_dp4a(q, get_int_b4(a[iy].qs, col + j), x);
            y = ggml_cuda_dp4a(q, get_int_b4(b[iy].qs, col + j), y);
        }
        sum.x += __low2float(a[iy].ds) * (x*sc);
        sum.y += __low2float(b[iy].ds) * (y*sc);
    }
    return make_float2(float(w.d)*sum.x, float(w.d)*sum.y);
}

static __device__ __forceinline__ float2 sm75_pair_dot(const block_q8_0 & w, const block_q8_1 * a,
                                                      const block_q8_1 * b, int iqs) {
    int x = 0, y = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q = get_int_b2(w.qs, iqs + j);
        x = ggml_cuda_dp4a(q, get_int_b4(a->qs, iqs + j), x);
        y = ggml_cuda_dp4a(q, get_int_b4(b->qs, iqs + j), y);
    }
    return make_float2(float(w.d)*__low2float(a->ds)*x, float(w.d)*__low2float(b->ds)*y);
}

template<ggml_type type, bool gate>
static __device__ __forceinline__ void sm75_pair_rows(
        const void * up, const void * gates, const block_q8_1 * a, const block_q8_1 * b,
        float * dst_a, float * dst_b, int offset, int stride, int blocks) {
    using weight = std::conditional_t<type == GGML_TYPE_Q6_K, block_q6_K, block_q8_0>;
    constexpr int lanes = ggml_cuda_type_traits<type>::qi / 2;
    constexpr int ratio = ggml_cuda_type_traits<type>::qk / QK8_1;
    const int iqs = 2*(threadIdx.x % lanes);
#pragma unroll 1
    for (int row = 0; row < 2; ++row) {
        float2 sum = {}, g = {};
        for (int k = threadIdx.x / lanes; k < blocks; k += 32/lanes) {
            const int wi = offset + row*stride + k;
            const auto v = sm75_pair_dot(((const weight *) up)[wi], a + k*ratio, b + k*ratio, iqs);
            sum.x += v.x;
            sum.y += v.y;
            if constexpr (gate) {
                const auto t = sm75_pair_dot(((const weight *) gates)[wi], a + k*ratio, b + k*ratio, iqs);
                g.x += t.x;
                g.y += t.y;
            }
        }
        sum = warp_reduce_sum<32>(sum);
        if constexpr (gate) {
            g = warp_reduce_sum<32>(g);
            sum.x *= ggml_cuda_op_silu_single(g.x);
            sum.y *= ggml_cuda_op_silu_single(g.y);
        }
        if (threadIdx.x == 0) {
            dst_a[row] = sum.x;
            dst_b[row] = sum.y;
        }
    }
}

// One Q6_K down block per row uses only 16 lanes. The first XOR step
// of the full warp only adds zero. Keep the remaining reduction tree.
template<bool gate>
static __global__ void sm75_q6_project(
        const void * up, const void * gates, const block_q8_1 * y, const int * ids, float * dst,
        int ids_stride, int stride_y, int channel_y, int stride_dst, int channel_dst) {
    constexpr int width = gate ? 32 : 16;
    constexpr int blocks = gate ? 8 : 1;
    const int lane = threadIdx.x % width;
    const int row = blockIdx.x * (128/width) + threadIdx.x/width;
    const int id = ids[blockIdx.z*ids_stride + blockIdx.y];
    const int out = blockIdx.z*stride_dst + blockIdx.y*channel_dst + row;
    if (id < 0) {
        if (!lane) {
            dst[out] = 0;
        }
        return;
    }
    y += blockIdx.z*stride_y + (gate ? 0 : blockIdx.y*channel_y);
    const int base = id*2048 + row*blocks;
    float sum = 0, g = 0;
#pragma unroll 2
    for (int i = 0; i < (gate ? 4 : 1); ++i) {
        const int k = i*2 + lane/16;
        const int iqs = 2*(lane % 16);
        sum += vec_dot_q6_K_q8_1(up, y + k*8, base + k, iqs);
        if constexpr (gate) {
            g += vec_dot_q6_K_q8_1(gates, y + k*8, base + k, iqs);
        }
    }
    sum = warp_reduce_sum<width>(sum);
    if constexpr (gate) {
        sum *= ggml_cuda_op_silu_single(warp_reduce_sum<width>(g));
    }
    if (!lane) {
        dst[out] = sum;
    }
}
