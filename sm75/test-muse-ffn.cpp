#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Pipe stdout to sha256sum in separate processes with the FFN flag off/on.
// Two passes exercise graph reuse. The second pass changes the activations.
int main() {
    ggml_backend_load_all();
    auto gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) {
        return 2;
    }
    std::mt19937 rng(7331);
    constexpr int k = 6656;
    for (int rows : {6144, 6912}) {
        std::vector<unsigned char> weights[2];
        for (auto & w : weights) {
            w.resize(rows * (k/32) * 34);
            for (size_t j = 0; j < w.size(); j += 34) {
                w[j] = rng();
                w[j + 1] = 24;
                for (int i = 2; i < 34; ++i) {
                    w[j + i] = rng();
                }
            }
        }
        for (int cols : {512, 640, 768, 639, 641, 32}) {
            auto ctx = ggml_init({4 << 20, nullptr, true});
            auto graph = ggml_new_graph(ctx);
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, cols);
            auto w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, rows);
            auto w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, rows);
            auto up = ggml_mul_mat(ctx, w_up, x);
            auto gate = ggml_mul_mat(ctx, w_gate, x);
            auto out = ggml_swiglu_split(ctx, gate, up);
            ggml_build_forward_expand(graph, out);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            if (!buf || ggml_nbytes(w_gate) != weights[0].size()) {
                return 3;
            }
            ggml_backend_tensor_set(w_up, weights[0].data(), 0, ggml_nbytes(w_up));
            ggml_backend_tensor_set(w_gate, weights[1].data(), 0, ggml_nbytes(w_gate));
            std::vector<float> act(k * cols), result(rows * cols), prev;
            for (int pass = 0; pass < 2; ++pass) {
                for (auto & a : act) {
                    a = std::uniform_real_distribution<float>(-1, 1)(rng);
                }
                ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));
                if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
                    return 4;
                }
                ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
                for (float v : result) {
                    if (!std::isfinite(v)) {
                        return 5;
                    }
                }
                if (pass && std::memcmp(result.data(), prev.data(), ggml_nbytes(out)) == 0) {
                    return 6;
                }
                if (std::fwrite(result.data(), sizeof(float), result.size(), stdout) != result.size()) {
                    return 7;
                }
                prev = result;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(gpu);
    return std::fflush(stdout) == 0 ? 0 : 8;
}
