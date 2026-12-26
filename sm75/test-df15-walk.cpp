#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

int main() {
    ggml_backend_load_all();
    auto gpu = ggml_backend_init_by_name("CUDA1", nullptr);
    if (!gpu) {
        return 2;
    }
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu));
    using walk_fn = bool (*)(ggml_backend_t, const ggml_tensor *, int32_t *);
    const auto walk = (walk_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_df7_walk");
    if (!walk) {
        return 3;
    }
    std::mt19937 rng(7331);
    int checks = 0;
    for (int rows : {15, 16, 17, 31, 32, 33}) {
        auto ctx = ggml_init({1024*1024, nullptr, true});
        auto * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6656, rows);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) {
            return 4;
        }
        const bool valid = rows == 16 || rows == 32;
        std::vector<float> lattice(6656*rows, -999);
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<int32_t> expected(32, -99), got = expected;
            for (int b = 0; b < rows/16; ++b) {
                int prev = 0;
                for (int i = 1; i < 16; ++i) {
                    auto * row = lattice.data() + (b*16 + i)*6656;
                    for (int k = 0; k < 16; ++k) {
                        row[k] = float(trial*2000 + b*1000 + i*16 + k);
                    }
                    for (int p = 0; p < 16; ++p) {
                        float * s = row + 16 + p*16;
                        for (int j = 0; j < 16; ++j) {
                            s[j] = trial < 4 ? float(rng()%13) : -1.0f;
                        }
                        if (trial == 4) {
                            s[1] = -0.0f;
                            s[2] = +0.0f;
                        } else if (trial == 5) {
                            s[3] = 0.0f;
                            s[4] = std::numeric_limits<float>::denorm_min();
                        } else if (trial == 6) {
                            s[i%2] = std::numeric_limits<float>::quiet_NaN();
                            s[9] = std::numeric_limits<float>::infinity();
                        }
                    }
                    const float * s = row + 16 + prev*16;
                    prev = int(std::max_element(s, s + 16) - s);
                    expected[1 + b*15 + i - 1] = int32_t(row[prev]);
                }
            }
            ggml_backend_tensor_set(src, lattice.data(), 0, ggml_nbytes(src));
            const bool ok = walk(gpu, src, got.data() + 1);
            ggml_backend_synchronize(gpu);
            if (!valid) {
                std::fill(expected.begin(), expected.end(), -99);
            }
            if (ok != valid || got != expected) {
                fprintf(stderr, "walk mismatch rows=%d trial=%d\n", rows, trial);
                return 5;
            }
            ++checks;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(gpu);
    printf("PASS: %d DF15 lattice and boundary cases\n", checks);
}
