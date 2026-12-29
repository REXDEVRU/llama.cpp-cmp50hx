#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <random>
#include <vector>

// Compare raw outputs from two separate processes (flags are read once).
// Each graph runs twice with different activations to exercise buffer reuse.
int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!backend) {
        return 2;
    }
    std::mt19937 rng(7331);
    for (int n : { 768, 512, 511, 16, 640, 639, 641, 256, 384, 255, 257, 383, 385, 32 }) {
        for (int k : { 6656, 2048, 6912, 6144 }) {
            auto ctx = ggml_init({ 4 << 20, nullptr, true });
            auto graph = ggml_new_graph(ctx);
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            std::vector<ggml_tensor *> outputs;
            const auto rows = k == 6656 ? std::vector<int>{ 2048, 128, 128, 2048 } : std::vector<int>{ 6656 };
            for (int m : rows) {
                auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
                auto y = ggml_mul_mat(ctx, w, x);
                ggml_build_forward_expand(graph, y);
                outputs.push_back(y);
            }
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) {
                return 3;
            }
            for (auto y : outputs) {
                auto w = y->src[0];
                std::vector<unsigned char> data(ggml_nbytes(w));
                for (size_t j = 0; j < data.size(); j += 34) {
                    data[j] = rng();
                    data[j + 1] = 24; // finite, small FP16 scale
                    for (int b = 2; b < 34; ++b) {
                        data[j + b] = rng();
                    }
                }
                ggml_backend_tensor_set(w, data.data(), 0, data.size());
            }
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<float> act(k*n);
                for (float & f : act) {
                    f = std::uniform_real_distribution<float>(-1, 1)(rng);
                }
                ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                    return 4;
                }
                for (auto y : outputs) {
                    std::vector<float> dst(ggml_nelements(y));
                    ggml_backend_tensor_get(y, dst.data(), 0, ggml_nbytes(y));
                    if (fwrite(dst.data(), sizeof(float), dst.size(), stdout) != dst.size()) {
                        return 5;
                    }
                }
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
    return fflush(stdout) == 0 ? 0 : 6;
}
