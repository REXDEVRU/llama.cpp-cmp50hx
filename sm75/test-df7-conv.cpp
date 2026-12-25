#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// The reference computes each sequence independently, including its zero left pad.
int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const char * name = argc > 1 ? argv[1] : "CPU";
    auto backend = ggml_backend_init_by_name(name, nullptr);
    if (!backend) {
        return 2;
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1, 1);
    int checks = 0;
    for (int width : {2048, 6656}) {
        for (int length = 1; length <= (width == 2048 ? 8 : 16); ++length) {
            for (int side : {0, 1}) {
                const int n = 3*length;
                auto ctx = ggml_init({4*1024*1024, nullptr, true});
                ggml_tensor * args[] = {
                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n),
                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width/4, n),
                    ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 2, 2),
                };
                auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, width, n, 1, 1, args, 3,
                        nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_df7_conv"));
                out->op_params[GGML_INTERNAL_OP_PARAMS] = side;
                out->op_params[GGML_INTERNAL_OP_PARAMS + 1] = length;
                auto graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, out);
                if (!ggml_backend_supports_op(backend, out)) {
                    return 3;
                }
                auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (!buf) {
                    return 4;
                }
                std::vector<float> data[3];
                for (int i = 0; i < 3; ++i) {
                    data[i].resize(ggml_nelements(args[i]));
                    for (auto & v : data[i]) {
                        v = dist(rng);
                    }
                    ggml_backend_tensor_set(args[i], data[i].data(), 0, ggml_nbytes(args[i]));
                }
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                    return 5;
                }
                std::vector<float> y(n*width);
                ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
                for (int seq = 0; seq < 3; ++seq) {
                    for (int t = 0; t < length; ++t) {
                        const int row = seq*length + t;
                        for (int c = 0; c < width; ++c) {
                            float sum = 0;
                            for (int tap = 0; tap <= 1 && tap <= t; ++tap) {
                                const int col = 2*side + tap;
                                const float w = data[2][col*width + c] + data[1][(4*row + col)*(width/16) + c/16];
                                sum += w * data[0][(row - tap)*width + c];
                            }
                            if (!(std::abs(y[row*width + c] - sum) <= 5e-7f)) {
                                std::fprintf(stderr, "mismatch length=%d side=%d row=%d c=%d\n", length, side, row, c);
                                return 1;
                            }
                        }
                    }
                }
                ++checks;
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(backend);
    std::printf("PASS %s: %d DF7 convolution cases\n", name, checks);
}
