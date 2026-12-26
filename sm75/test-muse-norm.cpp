#include "ggml.h"
#include "ggml-backend.h"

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
    for (int rows : {512, 768, 511, 16, 640, 639, 641}) {
        const bool eligible = rows == 512 || rows == 768 || (tiles && rows == 640);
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
