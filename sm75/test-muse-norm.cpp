#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Compare the optional post-NCCL kernel with a real BF16 reduction followed
// by the stock graph. Each pass changes inputs and reuses the same allocations.
int main() {
    ggml_backend_load_all();
    ggml_backend_t gpu[3];
    for (int d = 0; d < 3; ++d) {
        char name[16];
        snprintf(name, sizeof(name), "CUDA%d", d);
        gpu[d] = ggml_backend_init_by_name(name, nullptr);
        if (!gpu[d]) {
            return 2;
        }
    }
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu[0]));
    auto proc = [&](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
    using prefix_fn = int (*)(void *, ggml_tensor **, ggml_cgraph **);
    using upload_fn = bool (*)(ggml_tensor **, size_t, const void *, size_t);
    auto init = (ggml_backend_comm_init_t) proc("ggml_backend_comm_init");
    auto release = (ggml_backend_comm_free_t) proc("ggml_backend_comm_free");
    auto reduce = (ggml_backend_comm_allreduce_tensor_t) proc("ggml_backend_comm_allreduce_tensor");
    auto prefix = (prefix_fn) proc("ggml_backend_comm_reduce_prefix");
    auto upload = (upload_fn) proc("ggml_backend_set_mirrored");
    if (!init || !release || !reduce || !prefix || !upload) {
        return 3;
    }
    void * comm = init(gpu, 3);
    if (!comm) {
        return 4;
    }
    std::mt19937 rng(7331);
    constexpr int width = 6656;
    const char * flag = std::getenv("GGML_SM75_MUSE_640");
    const bool tiles = flag && std::strcmp(flag, "1") == 0;
    const char * small_flag = std::getenv("GGML_SM75_MUSE_SMALL");
    const bool small = small_flag && std::strcmp(small_flag, "1") == 0;
    for (int rows : {512, 768, 511, 16, 640, 639, 641, 256, 384, 255, 257, 383, 385, 32}) {
        const bool eligible = rows == 512 || rows == 768 || (tiles && rows == 640) ||
                              (small && (rows == 256 || rows == 384));
        ggml_context * ctx[3];
        ggml_tensor * x[3], * bias[3], * out[3], * weight[3];
        ggml_cgraph * graph[3];
        ggml_backend_buffer_t buf[3];
        for (int d = 0; d < 3; ++d) {
            ctx[d] = ggml_init({4 << 20, nullptr, true});
            graph[d] = ggml_new_graph(ctx[d]);
            x[d] = ggml_new_tensor_2d(ctx[d], GGML_TYPE_F32, width, rows);
            bias[d] = ggml_dup_tensor(ctx[d], x[d]);
            weight[d] = ggml_new_tensor_1d(ctx[d], GGML_TYPE_F32, width);
            auto norm = ggml_rms_norm(ctx[d], x[d], 1e-6f);
            out[d] = ggml_add(ctx[d], ggml_mul(ctx[d], norm, weight[d]), bias[d]);
            ggml_build_forward_expand(graph[d], ggml_neg(ctx[d], out[d]));
            buf[d] = ggml_backend_alloc_ctx_tensors(ctx[d], gpu[d]);
            if (!buf[d]) {
                return 5;
            }
            ggml_backend_buffer_set_usage(buf[d], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        }
        const size_t bytes = ggml_nbytes(x[0]);
        std::vector<float> in[3], ref[3], data(rows * width), result(rows * width);
        auto fill = [&](std::vector<float> & v) {
            for (float & a : v) {
                a = std::uniform_real_distribution<float>(-2, 2)(rng);
            }
        };
        for (int pass = 0; pass < 3; ++pass) {
            fill(data);
            if (upload(bias, 3, data.data(), bytes) != eligible) {
                return 6;
            }
            for (int d = 0; d < 3; ++d) {
                if (eligible) {
                    ggml_backend_tensor_get(bias[d], result.data(), 0, bytes);
                    if (memcmp(result.data(), data.data(), bytes)) {
                        return 7;
                    }
                }
                in[d].resize(rows * width);
                fill(in[d]);
                ggml_backend_tensor_set(x[d], in[d].data(), 0, bytes);
                ggml_backend_tensor_set(weight[d], data.data(), 0, ggml_nbytes(weight[d]));
                x[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                if (pass > 0 && d == pass) {
                    x[d]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            if (!eligible) {
                if (prefix(comm, x, graph)) {
                    return 8;
                }
                continue;
            }
            if (!reduce(comm, x)) {
                return 9;
            }
            for (int d = 0; d < 3; ++d) {
                if (ggml_backend_graph_compute(gpu[d], graph[d]) != GGML_STATUS_SUCCESS) {
                    return 10;
                }
                ref[d].resize(data.size());
                ggml_backend_tensor_get(out[d], ref[d].data(), 0, bytes);
                ggml_backend_tensor_set(x[d], in[d].data(), 0, bytes);
            }
            if (prefix(comm, x, graph) != 3) {
                return 11;
            }
            for (int d = 0; d < 3; ++d) {
                ggml_backend_synchronize(gpu[d]);
                ggml_backend_tensor_get(out[d], result.data(), 0, bytes);
                if (memcmp(result.data(), ref[d].data(), bytes)) {
                    fprintf(stderr, "mismatch rows=%d pass=%d rank=%d\n", rows, pass, d);
                    return 12;
                }
            }
        }
        for (int d = 0; d < 3; ++d) {
            ggml_backend_buffer_free(buf[d]);
            ggml_free(ctx[d]);
        }
        printf("PASS rows=%d eligible=%d\n", rows, eligible);
    }
    // Compare the entire split producer + collective + fused consumer with
    // the same producer and one BF16 collective. Keep the graph's use counts.
    using overlap_fn = bool (*)(void *, ggml_cgraph **, ggml_cgraph **, int, ggml_status *);
    auto overlap = (overlap_fn) proc("ggml_backend_comm_muse_overlap");
    const char * enabled = std::getenv("GGML_SM75_MUSE_OVERLAP");
    if (enabled && !strcmp(enabled, "1") && !overlap) {
        return 15;
    }
    const char * early_flag = std::getenv("GGML_SM75_MUSE_FFN_OVERLAP");
    const bool early = early_flag && !strcmp(early_flag, "1");
    if (early) {
        overlap = (overlap_fn) proc("ggml_backend_comm_muse_ffn_overlap");
        if (!overlap) {
            return 26;
        }
    }
    if (overlap) {
        constexpr int k = 2048;
        auto fill = [&](std::vector<float> & v) {
            for (float & a : v) {
                a = std::uniform_real_distribution<float>(-1, 1)(rng);
            }
        };
        std::vector<float> weights(k*width);
        fill(weights);
        std::vector<unsigned char> packed(ggml_row_size(GGML_TYPE_Q8_0, k)*width);
        if (ggml_quantize_chunk(GGML_TYPE_Q8_0, weights.data(), packed.data(), 0, width, k, nullptr) != packed.size()) {
            return 16;
        }
        for (int rows : {512, 640, 768, 256, 384, 641, 32}) {
            ggml_context * c[3];
            ggml_backend_buffer_t buffers[3];
            ggml_cgraph before[3], after[3], * cur[3], * next[3];
            ggml_tensor * x[3], * src[3], * out[3];
            ggml_tensor * swiglu[3], * down[3];
            std::vector<float> glu_ref[3], down_ref[3], sum_ref[3];
            std::vector<float> input(k*rows), residual(width*rows), got(width*rows), ref[3], projection[3];
            fill(residual);
            const size_t bytes = residual.size()*sizeof(float);
            for (int d = 0; d < 3; ++d) {
                c[d] = ggml_init({4 << 20, nullptr, true});
                auto * w = ggml_new_tensor_2d(c[d], GGML_TYPE_Q8_0, k, width);
                src[d] = ggml_new_tensor_2d(c[d], GGML_TYPE_F32, k, rows);
                auto * act = src[d];
                for (int op = 0; op < 4; ++op) {
                    act = ggml_neg(c[d], act);
                }
                x[d] = ggml_mul_mat(c[d], w, act);
                ggml_set_name(x[d], "attn_o_proj-1");
                auto * scale = ggml_new_tensor_1d(c[d], GGML_TYPE_F32, width);
                auto * bias = ggml_dup_tensor(c[d], x[d]);
                out[d] = ggml_add(c[d], ggml_mul(c[d], ggml_rms_norm(c[d], x[d], 1e-6f), scale), bias);
                auto * graph = ggml_new_graph(c[d]);
                if (early) {
                    const int hidden = d == 1 ? 6144 : 6912;
                    auto * norm = ggml_mul(c[d], ggml_rms_norm(c[d], out[d], 1e-6f), scale);
                    // Reproduce graph_optimize's MMVQ conversion link. It
                    // exists even when this particular batch requires MMQ.
                    auto * scratch = ggml_new_tensor_1d(c[d], GGML_TYPE_I8, ggml_row_size(GGML_TYPE_Q8_1, width) * 8);
                    scratch->extra = norm;
                    norm->extra = scratch;
                    auto * gate = ggml_mul_mat(c[d], ggml_new_tensor_2d(c[d], GGML_TYPE_Q8_0, width, hidden), norm);
                    auto * up = ggml_mul_mat(c[d], ggml_new_tensor_2d(c[d], GGML_TYPE_Q8_0, width, hidden), norm);
                    swiglu[d] = ggml_swiglu_split(c[d], gate, up);
                    down[d] = ggml_mul_mat(c[d], ggml_new_tensor_2d(c[d], GGML_TYPE_Q8_0, hidden, width), swiglu[d]);
                    ggml_build_forward_expand(graph, down[d]);
                } else {
                    ggml_build_forward_expand(graph, ggml_neg(c[d], out[d]));
                }
                if (graph->n_nodes != (early ? 14 : 9) || graph->nodes[4] != x[d]) {
                    return 17;
                }
                before[d] = after[d] = *graph;
                before[d].n_nodes = 5;
                after[d].nodes += 5;
                after[d].n_nodes -= 5;
                before[d].uid = after[d].uid = 0;
                cur[d] = &before[d];
                next[d] = &after[d];
                buffers[d] = ggml_backend_alloc_ctx_tensors(c[d], gpu[d]);
                if (!buffers[d]) {
                    return 18;
                }
                ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
                ggml_backend_tensor_set(scale, residual.data(), 0, width*sizeof(float));
                ggml_backend_tensor_set(bias, residual.data(), 0, bytes);
                ref[d].resize(got.size());
                projection[d].resize(got.size());
                if (early) {
                    auto ** n = next[d]->nodes;
                    if (n[7] != swiglu[d] || n[8] != down[d] || n[5] != swiglu[d]->src[0] ||
                            !ggml_node_has_n_uses(next[d], 4, 2) || !ggml_node_has_n_uses(next[d], 7, 1)) {
                        return 27;
                    }
                    // Distinct per-rank Q8_0 weights with finite half scales.
                    std::vector<unsigned char> data(ggml_nbytes(n[5]->src[0]));
                    for (int i : { 5, 6, 8 }) {
                        auto * matrix = n[i]->src[0];
                        if (ggml_nbytes(matrix) != data.size()) {
                            return 28;
                        }
                        for (size_t j = 0; j < data.size(); j += 34) {
                            data[j] = rng();
                            data[j + 1] = 8;
                            for (int b = 2; b < 34; ++b) {
                                data[j + b] = rng();
                            }
                        }
                        ggml_backend_tensor_set(matrix, data.data(), 0, data.size());
                    }
                    glu_ref[d].resize(ggml_nelements(swiglu[d]));
                    down_ref[d].resize(got.size());
                    sum_ref[d].resize(got.size());
                }
            }
            ggml_status status = GGML_STATUS_SUCCESS;
            if (overlap(comm, cur, next, 0, &status)) {
                return 19; // never split a three-contributor reduction
            }
            const bool eligible = rows == 512 || rows == 768 || (rows == 640 && tiles);
            // Run a normal full-size suffix on all ranks and a single
            // three-input BF16 reduction. Compare before and after the sum.
            auto check_ffn = [&](bool reference) {
                for (int d = 0; d < 3; ++d) {
                    auto suffix = *next[d];
                    const int skip = reference ? 3 : 8;
                    suffix.nodes += skip;
                    suffix.n_nodes -= skip;
                    if (ggml_backend_graph_compute_async(gpu[d], &suffix) != GGML_STATUS_SUCCESS) {
                        return false;
                    }
                }
                auto check = [&](ggml_tensor * t, std::vector<float> & expected) {
                    if (reference) {
                        ggml_backend_tensor_get(t, expected.data(), 0, ggml_nbytes(t));
                        return true;
                    }
                    std::vector<float> actual(expected.size());
                    ggml_backend_tensor_get(t, actual.data(), 0, ggml_nbytes(t));
                    return !memcmp(actual.data(), expected.data(), ggml_nbytes(t));
                };
                for (int d = 0; d < 3; ++d) {
                    ggml_backend_synchronize(gpu[d]);
                    if (!check(swiglu[d], glu_ref[d]) || !check(down[d], down_ref[d])) {
                        return false;
                    }
                }
                if (!reduce(comm, down)) {
                    return false;
                }
                for (int d = 0; d < 3; ++d) {
                    ggml_backend_synchronize(gpu[d]);
                    if (!check(down[d], sum_ref[d])) {
                        return false;
                    }
                    if (reference) {
                        ggml_backend_tensor_memset(swiglu[d], 0xff, 0, ggml_nbytes(swiglu[d]));
                        ggml_backend_tensor_memset(down[d], 0xff, 0, bytes);
                    }
                }
                return true;
            };
            for (int pass = 0; pass < 4; ++pass) {
                for (int d = 0; d < 3; ++d) {
                    x[d]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                    if (d == pass%3) {
                        x[d]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                    }
                    fill(input);
                    ggml_backend_tensor_set(src[d], input.data(), 0, ggml_nbytes(src[d]));
                }
                if (!eligible) {
                    if (overlap(comm, cur, next, 0, &status)) {
                        return 20;
                    }
                    break;
                }
                for (int d = 0; d < 3; ++d) {
                    if (ggml_backend_graph_compute_async(gpu[d], cur[d]) != GGML_STATUS_SUCCESS) {
                        return 21;
                    }
                }
                if (prefix(comm, x, next) != 3) {
                    return 22;
                }
                if (early) {
                    if (!check_ffn(true)) {
                        return 29;
                    }
                    // A miss on one rank must reject the entire submission.
                    auto * scaled = next[2]->nodes[4];
                    const auto flags = scaled->flags;
                    scaled->flags |= GGML_TENSOR_FLAG_OUTPUT;
                    if (overlap(comm, cur, next, 0, &status)) {
                        return 30;
                    }
                    scaled->flags = flags;
                    auto * scratch = static_cast<ggml_tensor *>(scaled->extra);
                    scratch->extra = nullptr;
                    if (overlap(comm, cur, next, 0, &status)) {
                        return 32;
                    }
                    scratch->extra = scaled;
                }
                for (int d = 0; d < 3; ++d) {
                    ggml_backend_synchronize(gpu[d]);
                    ggml_backend_tensor_get(out[d], ref[d].data(), 0, bytes);
                    if (d != pass%3) {
                        ggml_backend_tensor_get(x[d], projection[d].data(), 0, bytes);
                    }
                    // Poison the projection, norm output and last activation. The first
                    // three ops already ran in the reference for skip=3.
                    ggml_backend_tensor_set(x[d], residual.data(), 0, bytes);
                    ggml_backend_tensor_set(out[d], residual.data(), 0, bytes);
                    ggml_backend_tensor_set(x[d]->src[1], residual.data(), 0, ggml_nbytes(src[d]));
                }
                if (!overlap(comm, cur, next, pass%2 ? 3 : 0, &status) || status != GGML_STATUS_SUCCESS) {
                    return 23;
                }
                if (early && !check_ffn(false)) {
                    fprintf(stderr, "FFN mismatch rows=%d pass=%d\n", rows, pass);
                    return 31;
                }
                for (int d = 0; d < 3; ++d) {
                    ggml_backend_synchronize(gpu[d]);
                    if (early) {
                        auto * scaled = next[d]->nodes[4];
                        if (!scaled->extra || static_cast<ggml_tensor *>(scaled->extra)->extra != scaled) {
                            return 33;
                        }
                    }
                    if (d != pass%3) {
                        ggml_backend_tensor_get(x[d], got.data(), 0, bytes);
                        if (memcmp(got.data(), projection[d].data(), bytes)) {
                            fprintf(stderr, "projection mismatch rows=%d pass=%d rank=%d\n", rows, pass, d);
                            return 25;
                        }
                    }
                    ggml_backend_tensor_get(out[d], got.data(), 0, bytes);
                    if (memcmp(got.data(), ref[d].data(), bytes)) {
                        fprintf(stderr, "overlap mismatch rows=%d pass=%d rank=%d\n", rows, pass, d);
                        return 24;
                    }
                }
            }
            for (int d = 0; d < 3; ++d) {
                ggml_backend_buffer_free(buffers[d]);
                ggml_free(c[d]);
            }
            printf("PASS overlap rows=%d eligible=%d\n", rows, eligible);
            if (early && eligible) {
                printf("PASS FFN SwiGLU, down, BF16 sum rows=%d\n", rows);
            }
        }
    }
    // Check pitched KV export, including an offset, untouched halves, and fallback limits.
    for (int rows : {127, 128, 1835, 8192, 8193, 512, 146}) {
        auto ctx = ggml_init({4 << 20, nullptr, true});
        auto kv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, rows + 1);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu[0]);
        if (!buf) {
            return 13;
        }
        const size_t row = kv->nb[1];
        std::vector<unsigned char> data(ggml_nbytes(kv));
        for (auto & v : data) {
            v = rng();
        }
        ggml_backend_tensor_set(kv, data.data(), 0, data.size());
        for (int side : {0, 1}) {
            std::vector<unsigned char> dst(2 * row * rows, 0x5a);
            auto ref = dst;
            for (int i = 0; i < rows; ++i) {
                memcpy(ref.data() + (2*i + side)*row, data.data() + (i + 1)*row, row);
            }
            ggml_backend_tensor_get_2d(kv, dst.data() + side*row, row, row, rows, row, 2*row);
            if (ref != dst) {
                return 14;
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    puts("PASS interleaved KV export");
    release(comm);
    for (auto backend : gpu) {
        ggml_backend_free(backend);
    }
}
