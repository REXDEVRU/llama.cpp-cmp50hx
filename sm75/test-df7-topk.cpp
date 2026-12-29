#include "ggml-meta-replica.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

// Use uneven shards to exercise vocabulary offsets and non-aligned tails.
static ggml_backend_meta_split_state split(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state s = {};
    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
    s.n_segments = s.nr[0] = 1;
    s.ne[0] = t->ne[0]/4;
    s.ne[1] = t->ne[0]/3;
    s.ne[2] = t->ne[0] - s.ne[0] - s.ne[1];
    return s;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t devs[] = {
        ggml_backend_dev_by_name("CUDA0"),
        ggml_backend_dev_by_name("CUDA1"),
        ggml_backend_dev_by_name("CUDA2"),
    };
    if (!devs[0] || !devs[1] || !devs[2]) {
        return 2;
    }
    auto backend = ggml_backend_dev_init(ggml_backend_meta_device(devs, 3, split, nullptr), nullptr);
    if (!backend) {
        return 3;
    }
    std::mt19937 rng(7331);
    int checks = 0;
    for (int rows = 1; rows <= 33; ++rows) {
        for (int width : {4097, 202048, 248320}) {
            auto ctx = ggml_init({1024*1024, nullptr, true});
            auto * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) {
                return 4;
            }
            if (rows > 32) {
                std::vector<ggml_topk_pair> out(3*rows*2);
                if (ggml_backend_meta_topk(backend, src, 2, out.data(), out.size()*sizeof(out[0]))) {
                    return 7;
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                continue;
            }
            std::vector<float> logits(rows*width);
            for (int r = 0; r < rows; ++r) {
                auto first = logits.begin() + r*width;
                std::iota(first, first + width, -width/2);
                std::shuffle(first, first + width, rng);
            }
            // Reuse the allocation with new winners before each copy.
            for (int k : {2, 21, 128, 2}) {
                for (int r = 0; r < rows; ++r) {
                    auto first = logits.begin() + r*width;
                    std::rotate(first, first + 1, first + width);
                }
                ggml_backend_tensor_set(src, logits.data(), 0, ggml_nbytes(src));
                std::vector<ggml_topk_pair> out(3*rows*k);
                const size_t bytes = out.size()*sizeof(out[0]);
                if (ggml_backend_meta_topk(backend, src, k, out.data(), bytes - 1) != 0 ||
                    ggml_backend_meta_topk(backend, src, k, out.data(), bytes) != 3) {
                    return 5;
                }
                for (int r = 0; r < rows; ++r) {
                    // Grammar retry uses the synchronous meta getter at a nonzero row offset.
                    if (width == 202048 && k == 21 && (rows == 16 || rows == 32)) {
                        std::vector<float> raw(width);
                        const size_t bytes_row = width*sizeof(float);
                        ggml_backend_tensor_get(src, raw.data(), r*bytes_row, bytes_row);
                        if (std::memcmp(raw.data(), logits.data() + r*width, bytes_row) != 0) {
                            return 8;
                        }
                    }
                    std::vector<ggml_topk_pair> row;
                    for (int s = 0; s < 3; ++s) {
                        auto first = out.begin() + (s*rows + r)*k;
                        row.insert(row.end(), first, first + k);
                    }
                    std::sort(row.begin(), row.end(), [](const auto & a, const auto & b) { return a.logit > b.logit; });
                    for (int i = 0; i < k; ++i) {
                        const int col = row[i].id;
                        if (col < 0 || col >= width || row[i].logit != logits[r*width + col] ||
                                row[i].logit != width - 1 - width/2 - i) {
                            return 6;
                        }
                    }
                }
                ++checks;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
    std::printf("PASS: %d DF7 TP3 top-k cases\n", checks);
}
